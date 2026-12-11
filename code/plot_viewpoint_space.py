"""Section 3.2 figure: the method's viewpoint space and the gaps it leaves (Figure 2).

The viewpoint space is every surface point offset by d0 = 6 m along its face normal, kept only
when (in the method's order) it keeps the clearance C = 2 m from the ground, keeps C from the
building, and the segment back to its own surface point is unobstructed
(the_method.offset_candidates). Every test here is the method's own; the kept counts are
asserted equal to the_method.build_viewpoint_space.

Offsetting along face normals leaves gaps: around a convex edge the offsets of the two faces
part, and the wedge between them -- still 6 m from the facade -- holds no viewpoint; at concave
corners and on ledges the offsets are pruned. For each building:
  3D  : ray-traced (Open3D RaycastingScene, Lambert shading, shadows); the kept viewpoint space,
        with one 2 m height band in full colour and the rest faint.
  plan: that band from above -- the building's cross-section (mesh signed distance), the curve
        d0 from the facade (mesh distance), the band's kept viewpoints and pruned candidates, and
        the stretches of the curve with no viewpoint within 1.2 m drawn as gaps, with their share.
Panels are marked (a), (b), ... with no titles (the caption carries them). The figure is one column
(90 mm) wide; all panels share one height, chosen so they fill the width, and the figure's height
follows from it. More buildings add pairs to the row and every panel shrinks to fit.

    python plot_viewpoint_space.py                 # Easy, as in the paper
"""
from __future__ import annotations


import numpy as np
import open3d as o3d

import paths
import plot_style as S
import run_experiments as Q
import the_method as M

P = M.MethodParameters()
OUT = paths.GENERATED / "figures"
NAME = {"easy": "Easy", "mushroom": "Mushroom", "twin": "Twin towers", "concave": "Concave",
        "elevator": "Elevator", "inside_out": "Inside-out"}
KEPT, GROUND, NEAR, BLOCKED = 0, 1, 2, 3
COL = {KEPT: "#2C6FB7", GROUND: "#E69F00", NEAR: "#D55E00", BLOCKED: "#7B3294"}      # Okabe-Ito based
DARK = "#2B2B2B"


def rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


# =============================================================================
# The viewpoint space and the reason each candidate is pruned (the method's own tests, in its order)
# =============================================================================
def classify(B, pts, nrm):
    cand = pts + P.nominal_viewing_distance_m * nrm
    reason = np.full(len(pts), KEPT)
    reason[cand[:, 2] < P.clearance_m] = GROUND
    idx = np.flatnonzero(reason == KEPT)
    d = B.scene.compute_distance(o3d.core.Tensor(cand[idx].astype(np.float32))).numpy()
    reason[idx[d < P.clearance_m]] = NEAR
    idx = np.flatnonzero(reason == KEPT)
    off = cand[idx] - pts[idx]
    L = np.linalg.norm(off, axis=1)
    dirs = off / L[:, None]
    hit = B.scene.cast_rays(o3d.core.Tensor(np.hstack([pts[idx] + 1e-3 * dirs, dirs]).astype(np.float32)))
    reason[idx[~(hit["t_hit"].numpy() >= L - 1e-3 - P.occlusion_tolerance_m)]] = BLOCKED
    return cand, reason


def load(bld):
    mesh_name, npts = Q.BUILDINGS[bld]
    mesh, pts, nrm = M.load_surface(Q.DATA / mesh_name, npts, "face")
    B = M.Building(mesh, pts, nrm, P)
    cand, reason = classify(B, pts, nrm)
    ref = M.build_viewpoint_space(B, pts, nrm, P)
    assert len(ref) == int((reason == KEPT).sum()), (bld, len(ref), int((reason == KEPT).sum()))
    return B, mesh, pts, nrm, cand, reason


# =============================================================================
# Ray tracing of a mesh (Open3D) with depth-tested point splats
# =============================================================================
class PinholeCamera:
    """Perspective camera with a principal point, fitted so a set of world points fills the image."""

    def __init__(self, eye, target, up, f_px, cx, cy, w, h):
        self.eye = np.asarray(eye, float)
        self.f = (np.asarray(target, float) - self.eye) / np.linalg.norm(np.asarray(target, float) - self.eye)
        self.r = np.cross(self.f, up)
        self.r /= np.linalg.norm(self.r)
        self.u = np.cross(self.r, self.f)
        self.fpx, self.cx, self.cy, self.w, self.h = f_px, cx, cy, int(w), int(h)

    @classmethod
    def fit(cls, look, target, dist, fit_pts, h_px, margin=0.03):
        eye = np.asarray(target, float) + dist * np.asarray(look, float) / np.linalg.norm(look)
        cam = cls(eye, target, (0, 0, 1.0), 1.0, 0.0, 0.0, 1, 1)
        v = np.asarray(fit_pts, float) - eye
        z = v @ cam.f
        x, y = (v @ cam.r) / z, (v @ cam.u) / z
        span_y = (y.max() - y.min()) * (1 + 2 * margin)
        fpx = h_px / span_y
        w = int(np.ceil(fpx * (x.max() - x.min()) * (1 + 2 * margin)))
        cx = -fpx * (x.min() - margin * (x.max() - x.min()))
        cy = fpx * (y.max() + margin * (y.max() - y.min()))
        return cls(eye, target, (0, 0, 1.0), fpx, cx, cy, w, h_px)

    def rays(self):
        v, u = np.mgrid[0:self.h, 0:self.w]
        x = (u + 0.5 - self.cx) / self.fpx
        y = -(v + 0.5 - self.cy) / self.fpx
        d = self.f + x[..., None] * self.r + y[..., None] * self.u
        return (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)

    def project(self, p):
        v = np.atleast_2d(p) - self.eye
        z = v @ self.f
        return self.cx + self.fpx * (v @ self.r) / z, self.cy - self.fpx * (v @ self.u) / z, z


def render_building(B, cam, light, dots, ground=None):
    """dots: list of (points (n,3), rgb, radius_px, rim) drawn with a depth test against the mesh."""
    D = cam.rays()
    n = len(D)
    o = np.broadcast_to(cam.eye, D.shape).astype(np.float32)
    ans = B.scene.cast_rays(o3d.core.Tensor(np.hstack([o, D]).astype(np.float32)))
    t = ans["t_hit"].numpy().astype(float)
    nrm = ans["primitive_normals"].numpy().astype(float)
    hitb = np.isfinite(t)
    # ground plane z = 0 (the building stands on it)
    tg = np.where(D[:, 2] < -1e-6, -cam.eye[2] / np.where(D[:, 2] < -1e-6, D[:, 2], -1), np.inf)
    pg = cam.eye + np.where(np.isfinite(tg), tg, 0)[:, None] * D
    if ground is not None:                                       # (centre xy, half extents xy): a finite pad
        gc, gh = ground
        tg = np.where((np.abs(pg[:, 0] - gc[0]) <= gh[0]) & (np.abs(pg[:, 1] - gc[1]) <= gh[1]), tg, np.inf)
    hitg = np.isfinite(tg) & (tg < np.where(hitb, t, np.inf))
    hitb &= ~hitg
    tt = np.where(hitb, t, np.where(hitg, tg, np.inf))
    p = cam.eye + np.where(np.isfinite(tt), tt, 0)[:, None] * D
    nrm[hitg] = (0, 0, 1.0)
    flip = np.einsum("ij,ij->i", nrm, D) > 0
    nrm[flip] *= -1
    L = light / np.linalg.norm(light)
    hit = hitb | hitg
    sh = np.ones(n)
    so = (p[hit] + 2e-3 * nrm[hit]).astype(np.float32)
    sray = np.hstack([so, np.broadcast_to(L, so.shape).astype(np.float32)])
    sh[hit] = np.where(np.isfinite(B.scene.cast_rays(o3d.core.Tensor(sray))["t_hit"].numpy()), 0.0, 1.0)
    lam = np.clip(nrm @ L, 0, 1)
    img = np.ones((n, 3))
    img[hitb] = np.array([0.86, 0.86, 0.85]) * (0.42 + 0.58 * lam[hitb] * sh[hitb])[:, None]
    img[hitg] = np.array([0.965, 0.965, 0.96]) * (0.80 + 0.20 * sh[hitg])[:, None]
    zbuf = np.where(hit, tt * (D @ cam.f), np.inf).reshape(cam.h, cam.w)
    img = img.reshape(cam.h, cam.w, 3)
    for pts, colour, rad, rim in dots:
        x, y, z = cam.project(pts)
        order = np.argsort(-z)                                   # far to near: nearer points overwrite
        x, y, z = x[order], y[order], z[order]
        R = int(np.ceil(rad))
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                rr = np.hypot(dx, dy)
                if rr > rad:
                    continue
                ix, iy = np.round(x).astype(int) + dx, np.round(y).astype(int) + dy
                ok = (ix >= 0) & (ix < cam.w) & (iy >= 0) & (iy < cam.h)
                ix, iy, zz = ix[ok], iy[ok], z[ok]
                vis = zz <= zbuf[iy, ix] + 0.05
                c = np.asarray(colour) * (0.62 if (rim and rr > rad - 1.0) else 1.0)
                img[iy[vis], ix[vis]] = c
    return img


GAP = "#C51B7D"                 # gaps: 6 m from the facade, but no viewpoint there
FAINT = "#B4C8DE"               # kept viewpoints outside the highlighted band
BANDS = {"easy": (81.0, 83.0), "mushroom": (81.0, 83.0)}     # plan band (m); default: 2 m at mid-height


def band_of(bld, B):
    if bld in BANDS:
        return BANDS[bld]
    zc = 0.5 * B.points[:, 2].max()
    return zc - 1.0, zc + 1.0


def building_image(bld, B, cand, reason, band, h_px, ss=2):
    """The building and its kept viewpoint space; the viewpoints of one height band in full colour."""
    lo, hi = B.points.min(0), B.points.max(0)
    centre = 0.5 * (lo + hi)
    pad = P.nominal_viewing_distance_m + 0.5
    corners = np.array([[x, y, z] for x in (lo[0] - pad, hi[0] + pad) for y in (lo[1] - pad, hi[1] + pad)
                        for z in (0.0, hi[2] + pad)])
    az, el = np.radians(35), np.radians(24)
    look = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    cam = PinholeCamera.fit(look, centre, 4.0 * (hi[2] - lo[2]), corners, h_px * ss)
    cam.w -= cam.w % ss
    light = -0.55 * cam.r + 0.45 * cam.u - 0.70 * cam.f + np.array([0, 0, 0.6])
    s = ss * h_px / 2200.0
    kept = cand[reason == KEPT]
    inb = (kept[:, 2] >= band[0]) & (kept[:, 2] < band[1])
    dots = [(kept[~inb], rgb(FAINT), 2.0 * s, False), (kept[inb], rgb(COL[KEPT]), 5.0 * s, True)]
    img = render_building(B, cam, light, dots, ground=(centre[:2], 0.5 * (hi - lo)[:2] + pad + 4.0))
    h, w = img.shape[:2]
    img = img.reshape(h // ss, ss, w // ss, ss, 3).mean(axis=(1, 3))
    ink = np.flatnonzero((img < 0.985).any(axis=2).any(axis=1)), np.flatnonzero((img < 0.985).any(axis=2).any(axis=0))
    m = int(0.01 * img.shape[0])                                 # trim the blank margin, keep 1%
    return img[max(ink[0][0] - m, 0):ink[0][-1] + m + 1, max(ink[1][0] - m, 0):ink[1][-1] + m + 1]


def draw_plan(ax, B, cand, reason, band, tol=1.2, n=700):
    """Plan of one height band: the building's cross-section, the curve d0 from the facade, the kept
    viewpoints of the band, and the stretches of that curve no viewpoint lies on (the gaps)."""
    from scipy.spatial import cKDTree
    d0 = P.nominal_viewing_distance_m
    z0, z1 = band
    zm = 0.5 * (z0 + z1)
    inb = (cand[:, 2] >= z0) & (cand[:, 2] < z1)
    kept, pruned = cand[inb & (reason == KEPT)], cand[inb & (reason != KEPT)]
    sec = B.points[np.abs(B.points[:, 2] - zm) < 1.0][:, :2]
    lo, hi = sec.min(0) - d0 - PLAN_PAD, sec.max(0) + d0 + PLAN_PAD
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))
    q = o3d.core.Tensor(np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, zm)].astype(np.float32))
    dist = B.scene.compute_distance(q).numpy().reshape(gx.shape)
    # inside / outside without relying on a watertight mesh: "outside" is the free space connected to the
    # border of the plot (flood fill on the distance field), everything else is the building's cross-section
    from scipy import ndimage
    free, _ = ndimage.label(dist > 0.15)
    border = np.unique(np.r_[free[0], free[-1], free[:, 0], free[:, -1]])
    outside_mask = np.isin(free, border[border > 0])
    sd = np.where(outside_mask, dist, -dist)
    ext = (lo[0], hi[0], lo[1], hi[1])
    from matplotlib.colors import ListedColormap
    ax.imshow(np.where(sd < 0, 1.0, np.nan), extent=ext, origin="lower", cmap=ListedColormap(["#C4C4C4"]),
              interpolation="nearest", zorder=1)
    ax.contour(gx, gy, sd, levels=[0.0], colors=[DARK], linewidths=0.7, zorder=2)
    outside = np.where(sd > 0, dist, -1.0)              # the curve d0 OUTSIDE the building only
    cs = ax.contour(gx, gy, outside, levels=[d0], colors=["#8A8A8A"], linewidths=0.5, linestyles=[(0, (3, 2))],
                    zorder=2)
    tree = cKDTree(kept[:, :2]) if len(kept) else None
    total = gap_len = 0.0
    for path in cs.allsegs[0]:
        if len(path) < 2:
            continue
        cov = tree.query(path)[0] <= tol if tree is not None else np.zeros(len(path), bool)
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        total += seg.sum()
        gap_len += seg[~(cov[:-1] & cov[1:])].sum()
        g = np.where((~cov)[:, None], path, np.nan)
        ax.plot(g[:, 0], g[:, 1], color=GAP, lw=2.4, alpha=0.75, solid_capstyle="round", zorder=3)
    ax.scatter(pruned[:, 0], pruned[:, 1], s=7, marker="x", color=COL[NEAR], lw=0.6, zorder=4)
    ax.scatter(kept[:, 0], kept[:, 1], s=6, color=COL[KEPT], edgecolor="white", lw=0.25, zorder=5)
    # scale bar, 10 m
    xb, yb = lo[0] + 1.0, lo[1] + 0.8
    ax.plot([xb, xb + 10], [yb, yb], color=DARK, lw=1.0, solid_capstyle="butt", zorder=6)
    ax.text(xb + 5, yb + 0.5, "10 m", fontsize=7, ha="center", va="bottom", color=DARK, zorder=6)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_axis_off()
    return gap_len / total if total else 0.0


# =============================================================================
FIG_W = S.WIDTH_SINGLE          # single column; the height follows from the content so the panels fill the width
PLAN_PAD = 1.2                  # m of plan beyond the 6 m curve


def plan_aspect(B, band):
    """Width / height of the plan's data window (the same window draw_plan uses)."""
    d0, zm = P.nominal_viewing_distance_m, 0.5 * (band[0] + band[1])
    sec = B.points[np.abs(B.points[:, 2] - zm) < 1.0][:, :2]
    span = sec.max(0) - sec.min(0) + 2 * (d0 + PLAN_PAD)
    return span[0] / span[1]


def main(buildings=("easy",), h_px=1500):
    S.apply()
    MM = S.MM
    data = []
    for b in buildings:
        B, mesh, pts, nrm, cand, reason = load(b)
        band = band_of(b, B)
        img = building_image(b, B, cand, reason, band, h_px)
        data.append((b, B, pts, cand, reason, band, img, img.shape[1] / img.shape[0], plan_aspect(B, band)))
    # every panel shares one height H, chosen so the row of panels fills the column width exactly
    margin, gap = 0.5 * MM, 3.0 * MM
    top_pad, sep, leg_h = 4.0 * MM, 1.5 * MM, 12.5 * MM
    W = FIG_W
    H = (W - 2 * margin - gap * (2 * len(data) - 1)) / sum(d[7] + d[8] for d in data)
    fig_h = top_pad + H + sep + leg_h
    fig = S.plt.figure(figsize=(W, fig_h))
    y0 = (leg_h + sep) / fig_h
    x = margin
    letters = iter("abcdefghijklmnop")
    for b, B, pts, cand, reason, band, img, a_img, a_plan in data:
        for kind, a in (("3d", a_img), ("plan", a_plan)):
            ax = fig.add_axes((x / W, y0, H * a / W, H / fig_h))
            if kind == "3d":
                ax.imshow(img, interpolation="lanczos", aspect="auto")
                ax.set_axis_off()
            else:
                frac = draw_plan(ax, B, cand, reason, band)
            fig.text(x / W, (y0 * fig_h + H + 1.0 * MM) / fig_h, f"({next(letters)})", fontsize=8, ha="left",
                     va="bottom")
            x += H * a + gap
        kept, n = int((reason == KEPT).sum()), len(reason)
        print(f"{b}: {kept} of {n} kept ({100 * (1 - kept / n):.1f}% pruned); band {band}: gaps {100 * frac:.1f}% "
              f"of the d0 curve")
    band0 = data[0][5]
    handles = [S.plt.Line2D([], [], ls="none", marker="o", ms=4, mfc=COL[KEPT], mec="white", mew=0.4,
                            label=f"viewpoint at z = {band0[0]:.0f}–{band0[1]:.0f} m"),
               S.plt.Line2D([], [], ls="none", marker="o", ms=3.4, mfc=FAINT, mec="none",
                            label="viewpoint at other heights"),
               S.plt.Line2D([], [], ls="none", marker="x", ms=4, mec=COL[NEAR], mew=0.8, label="rejected candidate"),
               S.plt.Line2D([], [], color="#8A8A8A", lw=0.6, ls=(0, (3, 2)),
                            label=f"{P.nominal_viewing_distance_m:.0f} m from the façade"),
               S.plt.Line2D([], [], color=GAP, lw=2.4, alpha=0.75, label="gap: no viewpoint"),
               S.plt.Rectangle((0, 0), 1, 1, fc="#C4C4C4", ec=DARK, lw=0.6, label="building cross-section")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7, handlelength=1.6, columnspacing=1.4,
               bbox_to_anchor=(0.5, 0.0), frameon=False, borderaxespad=0.2)
    print(f"figure size {W / MM:.0f} x {fig_h / MM:.0f} mm")
    print("figure", S.save(fig, OUT, "F_viewpoint_space", final=True))


if __name__ == "__main__":
    main()
