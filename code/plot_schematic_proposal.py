"""Figure 3 (Section 4.1): what one viewpoint sees, and where it may move.

A synthetic facade patch (a vertical wall curved in plan, radius R) sampled as a
point cloud and triangulated, so the method's OWN code does every computation:
  * visibility: the_method.Building.visible (range 9 m, 90 deg field of view,
    facing, exact ray cast) for the four viewpoints drawn;
  * the proposal: Building.proposal_frame at viewpoint v (eigen-decomposition of
    the covariance of the points v sees, sigma = 1.5 sqrt(e), clamped to
    [0.001, 0.6] m), and 25 proposals drawn as refine_viewpoints draws them
    (one illustrative draw);
  * the selected proposal: refine_viewpoints itself scores the draw (Eq. 12; prev/next =
    the tour neighbours, coverage counts from the four viewpoints) and picks the move.
Panels:
  (a) the patch in 3D; points coloured by who sees them.
  (b) v's proposal distribution in the same frame (wall vertical), true scale, ray-traced
      by render_proposal.py: a curtain-wall facade, the proposal density as a translucent
      Gaussian cloud, its three principal axes through v (thick over +-sigma) labelled
      sigma_1, sigma_2 (along the facade) and sigma_3 (across it), the 25 proposals as
      spheres pinned to the plane through v, the selected one in green, and the 1 sigma
      ellipsoid as a vector wireframe over the render. Labels are vector text placed at
      the projected 3-D points.
R is chosen so the normal sigma lands near the measured medians (0.164 m easy,
0.176 m mushroom). The geometry is illustrative; the numbers on it are not drawn by hand.

    python plot_schematic_proposal.py
"""
from __future__ import annotations

import matplotlib.patheffects as pe
import numpy as np
import open3d as o3d

import paths
import plot_style as S
import render_proposal as RP
import the_method as M

P = M.MethodParameters()
OUT = paths.GENERATED / "figures"
BLUE, DARK, MID, LIGHT, ORANGE = "#2C6FB7", "#2B2B2B", "#A8A8A8", "#E4E4E4", "#D9822B"
GREEN = "#009E73"            # the selected proposal (Okabe-Ito bluish green)
WIRE = "#AD1457"             # the two central sections of the 1 sigma wireframe
WIRE_GREY = "#8C8C8C"        # the rest of the wireframe and the outline
VGOLD = "#C99700"            # v in panel (b) (not the cloud blue, the tour orange or green)
DIM = "#333333"              # dimension line d0 and the clearance tick
V, VPREV, VNEXT = r"$\mathbf{v}$", r"$\mathbf{v}_\mathrm{prev}$", r"$\mathbf{v}_\mathrm{next}$"

R = 41.0                     # plan radius of the facade (m)
W, H, STEP = 30.0, 24.0, 0.5  # patch width, height, sampling step (m)
D0 = P.nominal_viewing_distance_m
Z0 = 12.0                    # height of viewpoint v
AZIM, ELEV = 35, 26          # viewing direction of both panels (degrees)
RENDER_W, RENDER_H = 2300, 1500        # panel (b) render, pixels (x2 supersampled)
AXIS = np.array([0.0, -R])   # the facade cylinder's axis, in plan


def surface(u, z):
    """Arc length u along the facade, height z -> point and outward normal (+y)."""
    a = u / R
    p = np.stack([R * np.sin(a), R * np.cos(a) - R, z], axis=-1)
    n = np.stack([np.sin(a), np.cos(a), np.zeros_like(a)], axis=-1)
    return p, n


def build():
    us = np.arange(-W / 2, W / 2 + 1e-9, STEP)
    zs = np.arange(0.0, H + 1e-9, STEP)
    U, Z = np.meshgrid(us, zs)
    pts, nrm = surface(U, Z)
    nu, nz = len(us), len(zs)
    tri = []
    for i in range(nz - 1):
        for j in range(nu - 1):
            a, b, c, d = i * nu + j, i * nu + j + 1, (i + 1) * nu + j, (i + 1) * nu + j + 1
            tri += [(a, c, b), (b, c, d)]      # wound so face normals point +y
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(pts.reshape(-1, 3)),
                                     o3d.utility.Vector3iVector(np.array(tri)))
    pts, nrm = pts.reshape(-1, 3), nrm.reshape(-1, 3)
    return M.Building(mesh, pts, nrm, P), pts


def viewpoint(u, z):
    p, n = surface(np.array(u), np.array(z))
    return p + D0 * n


def on_facade(q, offset=0.0):
    """The point at height q[2] on the facade (plus `offset` along its normal) nearest to q."""
    radial = (q[:2] - AXIS) / np.linalg.norm(q[:2] - AXIS)
    return np.r_[AXIS + (R + offset) * radial, q[2]]


def rgb(hex_colour):
    return tuple(int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))


def main():
    S.apply()
    bld, pts = build()
    cams = {"v": viewpoint(0.0, Z0), "prev": viewpoint(-9.0, Z0), "next": viewpoint(9.0, Z0),
            "other": viewpoint(0.0, Z0 + 9.0)}
    count = np.zeros(len(pts), int)
    seen = {k: bld.visible(c) for k, c in cams.items()}
    for s in seen.values():
        count[s] += 1
    own = np.zeros(len(pts), bool)
    own[seen["v"]] = True
    unique, shared = own & (count == 1), own & (count > 1)
    others, unseen = ~own & (count > 0), count == 0
    c = cams["v"]
    axes, sig = bld.proposal_frame(c)
    raw = P.proposal_scale * np.sqrt(np.linalg.eigvalsh(np.cov(pts[bld._simple_visible(c, exact=False)].T))[::-1])
    print(f"v sees {own.sum()} points, {unique.sum()} only by v; sigmas {np.round(sig, 3)} (unclamped {np.round(raw, 2)})")
    u_, s_, w_ = np.linalg.svd(bld.covariance_from_frame((axes, sig)))
    normals = np.random.default_rng(3).standard_normal((P.proposals_per_viewpoint, 3))
    props = normals @ (np.sqrt(s_)[:, None] * w_) + c
    # the method's own refinement step picks the move (Eq. 12)
    pos = np.array([c, cams["prev"], cams["next"], cams["other"]])
    own_vis = [np.sort(seen[k]) for k in ("v", "prev", "next", "other")]
    sn = np.zeros((len(pos),) + normals.shape)
    sn[0] = normals
    _, mv, _ = M.refine_viewpoints(bld, pos, own_vis, count, np.repeat(pos[1:2], len(pos), 0),
                                   np.repeat(pos[2:3], len(pos), 0), sn, [0])
    k = np.flatnonzero(np.all(np.isclose(props, mv[0]), axis=1))
    chosen = int(k[0]) if k.size else None
    print("selected proposal", chosen, "displacement on frame axes", np.round((mv[0] - c) @ axes, 3))

    fig = S.plt.figure(figsize=(S.WIDTH_DOUBLE, 80 * S.MM))
    ax = fig.add_axes((-0.08, 0.14, 0.62, 0.86), projection="3d")
    bx = fig.add_axes((0.40, 0.15, 0.60, 0.74))
    ax.set_facecolor("none")
    ax.computed_zorder = False   # draw in a fixed order: surface points behind markers, labels on top

    # ---- (a) what v sees ---------------------------------------------------------
    for mask, col, s in ((unseen, LIGHT, 0.6), (others, MID, 0.9), (shared, DARK, 1.3), (unique, BLUE, 1.5)):
        ax.scatter(*pts[mask].T, s=s, c=col, depthshade=False, lw=0, zorder=1)
    sp = pts[own]
    rel = sp - c
    ang = np.arctan2(rel[:, 2], rel[:, 0])
    for a in np.linspace(-np.pi, np.pi, 12, endpoint=False):     # field of view: rays to the seen outline
        k = np.flatnonzero(np.abs(np.angle(np.exp(1j * (ang - a)))) < 0.12)
        if k.size:
            far = sp[k[np.argmax(np.linalg.norm(rel[k], axis=1))]]
            ax.plot(*np.c_[c, far], color=BLUE, lw=0.35, alpha=0.7, zorder=2)
    tour = np.array([viewpoint(-W / 2, Z0), cams["prev"], c, cams["next"], viewpoint(W / 2, Z0)])
    ax.plot(*tour[1:4].T, color=ORANGE, lw=1.2, zorder=3)
    for seg in (tour[:2], tour[3:]):
        ax.plot(*seg.T, color=ORANGE, lw=1.0, ls=(0, (2, 1.5)), zorder=3)
    for k in ("prev", "next", "other"):
        ax.scatter(*cams[k], s=14, c="white", edgecolors=DARK, lw=0.8, depthshade=False, zorder=5)
    ax.scatter(*c, s=26, c=BLUE, edgecolors="white", lw=0.6, depthshade=False, zorder=5)
    halo = dict(path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    for k, t_ in (("prev", VPREV), ("next", VNEXT), ("other", "another viewpoint")):
        ax.text(*(cams[k] + [0, 0, 1.8]), t_, fontsize=7, ha="center", color=DARK, zorder=6, **halo)
    ax.text(*(c + [0, 0, -2.6]), V, fontsize=8, ha="center", color=BLUE, zorder=6, **halo)
    ax.set_xlim(-W / 2, W / 2)
    ax.set_ylim(-6, 9)
    ax.set_zlim(0, 24)
    ax.set_box_aspect((W, 15, 24), zoom=1.08)
    ax.view_init(elev=ELEV, azim=90 - AZIM)                        # the same viewing direction as (b)'s camera
    ax.set_axis_off()
    ax.text2D(0.08, 0.98, f"(a) coverage through viewpoint {V}", transform=ax.transAxes, fontsize=8, va="top")
    ax.text2D(0.08, 0.925, "synthetic curved façade", transform=ax.transAxes, fontsize=7, va="top", color="#555555")

    # ---- (b) where v may move: ray-traced, same world frame as (a) (wall vertical) ------------
    ih, iv = sorted((0, 1), key=lambda i: abs(axes[2, i]))
    th = axes[:, ih] * np.sign(axes[0, ih])                        # along the facade (horizontal)
    tv = axes[:, iv] * np.sign(axes[2, iv])                        # along the facade (vertical)
    nn = axes[:, 2] * np.sign(axes[1, 2])                          # across: away from the facade
    E = np.c_[th, nn, tv]
    radii = np.array([sig[ih], sig[2], sig[iv]])
    L = 1.0
    DARKF, WHITE = (0.16, 0.16, 0.16), (0.97, 0.97, 0.97)
    rods = []
    for vec, s_ in ((th, sig[ih]), (tv, sig[iv]), (nn, sig[2])):
        rods += [(c, vec, s_, 0.024, DARKF), (c, vec, L, 0.009, DARKF)]   # thick over +-sigma, thin beyond
    blue, vcol, green = rgb(BLUE), rgb(VGOLD), rgb(GREEN)
    spheres = [(c, 0.065, vcol)] + [(q, 0.055 if i == chosen else 0.038, green if i == chosen else WHITE)
                                    for i, q in enumerate(props)]
    look = np.array([np.sin(np.radians(AZIM)) * np.cos(np.radians(ELEV)),
                     np.cos(np.radians(AZIM)) * np.cos(np.radians(ELEV)), np.sin(np.radians(ELEV))])
    target, fov = c - 0.45 * nn, 40
    if chosen is not None:                                         # frame v AND the selected proposal
        move = props[chosen] - c
        rods.append((c + move / 2, move / np.linalg.norm(move), np.linalg.norm(move) / 2, 0.011, green))
        target, fov = target + 0.25 * move, 46
    cam = RP.Camera(eye=c + 4.4 * look, target=target, up=(0, 0, 1), fov_deg=fov,
                    width=RENDER_W, height=RENDER_H)
    Ldir = 0.35 * th + 1.0 * nn + 0.30 * np.array([0, 0, 1.0])
    # Pins: each proposal to the plane through v (drawn as its rim only, so nothing behind it is
    # veiled), with a dot where it lands; v alone gets the long line to the facade (d0).
    lines, dots = [], []
    for i, q in enumerate(props):
        h = float((q - c) @ nn)
        foot = q - h * nn
        col_l = green if i == chosen else (0.42, 0.42, 0.42)
        if abs(h) > 0.01:
            lines.append(((q + foot) / 2, nn, abs(h) / 2, 0.0035, col_l))
        dots.append((foot, 0.018, green if i == chosen else (0.22, 0.22, 0.22)))
    foot_v = on_facade(c)
    seg = c - foot_v
    lines.append(((c + foot_v) / 2, seg / np.linalg.norm(seg), np.linalg.norm(seg) / 2, 0.005, vcol))
    dots.append((foot_v, 0.07, vcol))                                # v's base on the facade, in v's colour
    scene = {
        "facade": dict(R=R, xb=0.97 * R, z0=-40.0, z1=60.0, floor=3.6, spandrel=1.0, bay=1.5, z_off=0.0,
                       spandrel_colour=(0.87, 0.87, 0.86), glass_colour=(0.70, 0.73, 0.77),
                       frame_colour=(0.50, 0.51, 0.53)),
        # the cloud tints only what lies behind it (on_objects = 0): proposals and axes stay sharp
        "cloud": dict(c=c, R=E, radii=radii, colour=blue, rho=4.5, k_light=2.6, ambient=0.25, diffuse=1.05,
                      n_samples=56, extent=3.2, on_objects=0.0),
        "plane": dict(c=c, normal=nn, radius=2.0, alpha=0.0, colour=(0.97, 0.97, 0.97), mark=0.0, rim=0.018),
        "rods": rods, "spheres": spheres, "lines": lines, "dots": dots,
        "fog": dict(t0=float(np.linalg.norm(cam.eye - c)) - 1.5, ell=5.0, fmax=0.65)}
    img = RP.render(cam, scene, light_dir=Ldir)
    bx.imshow(img, extent=(0, RENDER_W, RENDER_H, 0), interpolation="lanczos")
    bx.set_xlim(0, RENDER_W)
    bx.set_ylim(RENDER_H, 0)
    bx.set_axis_off()

    # 1 sigma ellipsoid as vector lines over the render: the ring in the facade plane, plus slices
    # above and below the centre (planes normal to t2) and left and right of it (normal to t1).
    # A point is drawn solid where the ellipsoid surface faces the camera there, faint where it faces away.
    Er = E * radii                          # columns: the principal semi-axes (th, nn, tv)
    ph = np.linspace(0, 2 * np.pi, 361)
    Minv = E @ np.diag(1 / radii ** 2) @ E.T                    # surface normal ~ Minv (p - c)
    rings = [(0.0, 0, 2)]                                       # (offset in sigma, axis i, axis j) of E columns
    for f in (-0.75, -0.4, 0.0, 0.4, 0.75):
        rings += [(f, 0, 1, 2), (f, 2, 1, 0)]                  # slice normal to column 2 (t2) / column 0 (t1)
    for ring_def in rings:
        if len(ring_def) == 3:
            f, i, j = ring_def
            centre, s_ = c, 1.0
        else:
            f, i, j, kk = ring_def
            centre, s_ = c + f * Er[:, kk], np.sqrt(1 - f * f)
        ring = centre + s_ * (np.outer(np.cos(ph), Er[:, i]) + np.outer(np.sin(ph), Er[:, j]))
        xy = np.array([cam.project(p) for p in ring])
        facing = np.einsum("ij,ij->i", (ring - c) @ Minv, cam.eye - ring) >= 0
        colour = WIRE if (len(ring_def) == 4 and f == 0.0) else WIRE_GREY   # the two central sections
        for mask, a in ((facing, 0.95), (~facing, 0.30)):
            seg = np.where(mask[:, None], xy, np.nan)
            bx.plot(seg[:, 0], seg[:, 1], color=colour, lw=0.4, ls="-", alpha=a, zorder=5 if colour == WIRE else 4)
    # silhouette: in whitened coordinates the contour from the eye e is the circle y.e = 1 on the unit sphere
    e = np.linalg.solve(Er, cam.eye - c)
    k = e / (e @ e)
    rho_ = np.sqrt(1 - 1 / (e @ e))
    u_ = np.cross(e, [0, 0, 1.0] if abs(e[2]) < 0.9 * np.linalg.norm(e) else [1.0, 0, 0])
    u_ /= np.linalg.norm(u_)
    w_ = np.cross(e / np.linalg.norm(e), u_)
    sil = c + (k + rho_ * (np.outer(np.cos(ph), u_) + np.outer(np.sin(ph), w_))) @ Er.T
    xy = np.array([cam.project(p) for p in sil])
    bx.plot(xy[:, 0], xy[:, 1], color=WIRE_GREY, lw=0.4, ls="-", zorder=4)

    pc = np.array(cam.project(c))
    # sigma_1, sigma_2 tangential and sigma_3 normal, as in Eq. 17
    for vec, s_, name, raw_s in ((-th, sig[ih], "σ$_1$", raw[ih]), (tv, sig[iv], "σ$_2$", raw[iv]),
                                 (nn, sig[2], "σ$_3$", None)):              # sigma_1 labelled at its far end
        tip = np.array(cam.project(c + vec * L))
        u = (tip - pc) / np.linalg.norm(tip - pc)                   # screen direction of the axis (y down)
        label = f"{name} = {s_:.2f} m" + (f"\n(clamped from {raw_s:.1f} m)" if raw_s and raw_s > s_ else
                                          " (normal)" if raw_s is None else "")
        bx.annotate(label, tuple(tip), xytext=(10 * u[0], -10 * u[1]), textcoords="offset points", fontsize=7,
                    color=DARK, ha="left" if u[0] > 0.3 else ("right" if u[0] < -0.3 else "center"),
                    va="top" if u[1] > 0.3 else ("bottom" if u[1] < -0.3 else "center"))
    xv, yv = cam.project(c)
    bx.annotate(V, (xv, yv), xytext=(-9, 7), textcoords="offset points", fontsize=8, color=VGOLD, ha="center",
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])

    # engineering dimension line: v to the facade (d0), with a tick at the clearance C from the wall
    end = np.r_[AXIS + R * (c[:2] - AXIS) / np.linalg.norm(c[:2] - AXIS), c[2]]   # = foot_v, rounded as drawn
    p1, p2 = np.array(cam.project(c)), np.array(cam.project(end))
    pcl = np.array(cam.project(on_facade(c, P.clearance_m)))
    dv = (p2 - p1) / np.linalg.norm(p2 - p1)
    perp = np.array([-dv[1], dv[0]])
    if perp[1] > 0:                                    # offset to the upper side (image y points down)
        perp = -perp
    off, gap, over = 0.016 * RENDER_W, 0.004 * RENDER_W, 0.005 * RENDER_W
    for a_ in (p1, p2):                               # extension lines
        e0, e1 = a_ + perp * gap, a_ + perp * (off + over)
        bx.plot([e0[0], e1[0]], [e0[1], e1[1]], color=DIM, lw=0.4, zorder=6)
    q1, q2, qc = p1 + perp * off, p2 + perp * off, pcl + perp * off
    bx.annotate("", xy=tuple(q2), xytext=tuple(q1), zorder=6,
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.35,head_width=0.14", lw=0.5, color=DIM,
                                shrinkA=0, shrinkB=0))
    t0, t1_ = qc - perp * 0.005 * RENDER_W, qc + perp * 0.005 * RENDER_W   # clearance tick
    bx.plot([t0[0], t1_[0]], [t0[1], t1_[1]], color=DIM, lw=0.6, zorder=6)
    ang = np.degrees(np.arctan2(-dv[1], dv[0]))
    ang = ang - 180 if ang > 90 else (ang + 180 if ang < -90 else ang)
    mid = 0.5 * (q1 + q2) + perp * 0.004 * RENDER_W
    bx.text(mid[0], mid[1], "d$_0$ = 6 m", fontsize=7, color=DIM, rotation=ang, rotation_mode="anchor",
            ha="center", va="bottom", zorder=6)
    lc = pcl - perp * 0.006 * RENDER_W                      # below v's own line, clear of the d0 label
    bx.text(lc[0], lc[1], f"C = {P.clearance_m:.0f} m", fontsize=7, color=DIM, rotation=ang,
            rotation_mode="anchor", ha="center", va="top", zorder=6)
    fig.text(0.47, 0.975, f"(b) local refinement at viewpoint {V}", fontsize=8, va="top")
    fig.text(0.47, 0.935, "proposal distribution on the same façade, true scale", fontsize=7, va="top",
             color="#555555")

    pt = lambda col, label, ms=3.6: S.plt.Line2D([], [], ls="none", marker="o", ms=ms, color=col, mec="none", label=label)
    ln = lambda col, label, **k: S.plt.Line2D([], [], color=col, label=label, **k)
    handles = [pt(BLUE, f"seen only by {V}"), pt(DARK, f"seen by {V} and another"), pt(MID, "seen by others only"),
               pt(LIGHT, "not seen"), ln(ORANGE, "tour", lw=1.2), pt(VGOLD, f"{V} in (b)", ms=4.2),
               S.plt.Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec=DARK, label="proposal (25 drawn)"),
               pt(GREEN, f"selected ({V} moves here)", ms=4.2),
               S.plt.Rectangle((0, 0), 1, 1, fc=BLUE, alpha=0.6, ec="none", label="proposal density"),
               ln(WIRE_GREY, "1σ ellipsoid (~20% of proposals)", lw=0.8),
               ln(WIRE, f"1σ sections through {V}", lw=0.8),
               ln(DARK, "principal axes (thick: ±σ)", lw=1.8),
               S.plt.Rectangle((0, 0), 1, 1, fc="none", ec="#9A9A9A", lw=0.5, label=f"plane through {V}"),
               ln("#6B6B6B", "pin to that plane", lw=0.6, marker="o", ms=2.8, mfc="#383838", mec="none",
                  markevery=[1])]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, handlelength=1.6, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.0), frameon=False)
    print("figure", S.save(fig, OUT, "F_schematic_proposal", final=True))


if __name__ == "__main__":
    main()
