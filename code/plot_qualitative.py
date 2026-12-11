"""Section 5 qualitative figure: where the viewpoints go, what they leave uncovered,
and in what order the tour visits them (Figure 4).

Easy, 90% target, seed 42. Three solutions, each seen from two opposite sides
(front: azimuth 35 deg, back: 215 deg), so every viewpoint and tour edge is drawn
once at full strength on the side it faces:
  (a) the method's initial set (uniform draw from the viewpoint space),
  (b) the method's returned set,
  (c) path-aware greedy theta = 0.5, trimmed, at the matched rung (the Table 2
      comparator: first rung whose total coverage is >= the method's).
The building is the cleaned mesh, Lambert-shaded; a triangle is drawn in the
"not covered" colour when its nearest surface sample is seen by no viewpoint of
that solution (the_method.Building.visible, the full model with the ray cast; the
same coverage the tables report). The tour is coloured by visiting order.
Data: results/trace/easy_t90_rth05_s42.json (record_trace re-run,
identical to final/easy_t90_rth05_s42.json) and baselines/easy__pa05_picks.npz.
Tours are recomputed with the_method.final_tour, the reported tour.
Occlusion: mplot3d does not hide anything, so each tour edge is sampled every 0.5 m and a
piece is drawn only when a ray from it towards the reader misses the mesh (orthographic view,
so the test is exact up to the sampling); triangles facing away are not drawn.

    python plot_qualitative.py
"""
from __future__ import annotations

import json

import numpy as np
import open3d as o3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from scipy.spatial import cKDTree

import analyse_results as A
import baselines as B
import paths as P
import plot_style as S
import run_experiments as Q
import the_method as M

OUT = P.GENERATED / "figures"
BLD, T, SEED = "easy", 90, 42
from matplotlib.colors import LinearSegmentedColormap
# viridis without its pale yellow end (invisible on grey): start = green, end = dark purple
CMAP = LinearSegmentedColormap.from_list("order", S.plt.get_cmap("viridis")(np.linspace(0.78, 0.0, 256)))
GAP = np.array([0.85, 0.42, 0.33])               # not-covered surface (muted red)
ELEV, AZIMS = 14, (35, 215)
LIGHT = np.array([0.55, 0.15, 0.82]) / np.linalg.norm([0.55, 0.15, 0.82])


def load_mesh(bld=BLD):
    mesh_name, npts = Q.BUILDINGS[bld]
    m = o3d.io.read_triangle_mesh(str(Q.DATA / mesh_name))
    m.compute_triangle_normals()
    v, f = np.asarray(m.vertices), np.asarray(m.triangles)
    nrm = np.asarray(m.triangle_normals).copy()
    cen = v[f].mean(1)
    radial = np.c_[cen[:, :2], np.zeros(len(cen))]
    if bld == "easy":                                     # one tower about the origin: orient walls outward
        flip = (np.einsum("ij,ij->i", nrm, radial) < 0) & (np.abs(nrm[:, 2]) < 0.9)
        flip |= (np.abs(nrm[:, 2]) >= 0.9) & (np.sign(nrm[:, 2]) != np.sign(cen[:, 2] - 84.5))
        nrm[flip] *= -1
        nrm_mode = "oriented"
    else:                                                 # any other mesh: visibility by ray, two-sided light
        nrm_mode = "rays"
    mesh, points, normals = M.load_surface(Q.DATA / mesh_name, npts, "face")
    building = M.Building(mesh, points, normals, M.MethodParameters())
    nearest = cKDTree(points).query(cen)[1]
    return v[f], nrm, building, nearest, nrm_mode


def covered(building, positions):
    hit = np.zeros(len(building.points), bool)
    for c in positions:
        hit[building.visible(c)] = True
    return hit


def draw(ax, positions, gap_tri, tri, nrm, azim, scene, mode="oriented", zoom=0.95):
    order, _ = M.final_tour(positions, M.MethodParameters())
    p = positions[order]
    t = np.linspace(0.08, 1.0, len(p))
    az, el = np.radians(azim), np.radians(ELEV)
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    if mode == "oriented":
        vis = nrm @ view > 0
    else:                                                  # a triangle shows when a ray from just in front
        cen = tri.mean(1)                                  # of its centre towards the reader misses the mesh
        rays = np.c_[cen + 0.05 * view, np.broadcast_to(view, cen.shape)].astype(np.float32)
        vis = ~np.isfinite(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())
        nrm = nrm * np.sign(nrm @ view + 1e-12)[:, None]   # light the side that faces the reader
    rot = np.radians(azim - AZIMS[0])                      # the light turns with the view, so both
    c_, s_ = np.cos(rot), np.sin(rot)                      # sides are lit the same way
    light = np.array([c_ * LIGHT[0] - s_ * LIGHT[1], s_ * LIGHT[0] + c_ * LIGHT[1], LIGHT[2]])
    shade = 0.50 + 0.42 * np.clip(nrm[vis] @ light, 0, 1)
    base = np.where(gap_tri[vis, None], GAP[None, :] * (0.55 + 0.45 * shade[:, None]),
                    np.repeat(shade[:, None], 3, axis=1))
    ax.add_collection3d(Poly3DCollection(tri[vis], facecolors=np.c_[base, np.ones(vis.sum())],
                                         edgecolors="none", lw=0, antialiased=False))
    # true occlusion: a point is hidden when a ray from it towards the reader hits the building
    def unblocked(q):
        rays = np.c_[q + 0.05 * view, np.broadcast_to(view, q.shape)].astype(np.float32)
        return ~np.isfinite(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())
    pieces, colours = [], []
    for k in range(len(p) - 1):                            # each tour edge sampled every 0.5 m
        n = max(2, int(np.ceil(np.linalg.norm(p[k + 1] - p[k]) / 0.5)) + 1)
        q = p[k] + np.linspace(0, 1, n)[:, None] * (p[k + 1] - p[k])
        ok = unblocked(q)
        for i in range(n - 1):
            if ok[i] and ok[i + 1]:
                pieces.append(q[i:i + 2])
                colours.append(CMAP(0.5 * (t[k] + t[k + 1])))
    ax.add_collection3d(Line3DCollection(pieces, colors=colours, lw=0.9))
    pn = unblocked(p)
    ax.scatter(*p[pn].T, s=4.5, c=CMAP(t[pn]), depthshade=False, lw=0)
    for k, mk in ((0, "^"), (len(p) - 1, "s")):
        if pn[k]:
            ax.scatter(*p[k], s=22, marker=mk, c=[CMAP(t[k])], edgecolors="black", lw=0.5, depthshade=False)
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    mid, lim, top = 0.5 * (lo[:2] + hi[:2]), 0.5 * (hi[:2] - lo[:2]).max() + 9, hi[2] + 7
    ax.set_xlim(mid[0] - lim, mid[0] + lim)
    ax.set_ylim(mid[1] - lim, mid[1] + lim)
    ax.set_zlim(0, top)
    ax.set_box_aspect((2 * lim, 2 * lim, top), zoom=zoom)
    ax.set_proj_type("ortho")                             # matches the parallel-ray occlusion test
    ax.computed_zorder = False                            # mesh first, then visible tour pieces on top
    ax.view_init(elev=ELEV, azim=azim)
    ax.set_axis_off()


def main(bld=BLD, target=T, seed=SEED, height_mm=100, zoom=0.95, aw=0.42):
    S.apply()
    trace = P.RESULTS / "trace" / f"{bld}_t{target}_rth05_s{seed}.json"
    stored = json.loads((P.RESULTS / "final" / f"{bld}_t{target}_rth05_s{seed}.json").read_text())
    run = json.loads(trace.read_text())
    assert abs(run["path_length_m"] - stored["path_length_m"]) < 1e-6, "trace run does not reproduce final/"
    rung = next(r for r in A.ladder(bld, "pa05") if r["coverage_pct"] >= run["coverage_pct"])
    picks = A._picks(bld, "pa05")
    pos, ptr, idx = B.prefix(picks, rung["budget"])
    greedy = pos[B.trim_redundant(pos, ptr, idx, int(picks["n_points"]))]
    final_set = np.array(run["viewpoints"])

    tri, nrm, building, nearest, mode = load_mesh(bld)
    sets = [("MANTLE, start", np.array(run["initial"]["viewpoints"]), run["initial"]["coverage_pct"]),
            ("MANTLE, returned", final_set, run["coverage_pct"]),
            ("Path-aware greedy θ = 0.5", greedy, rung["coverage_pct"])]
    sets = [(f"({chr(97 + i)}) {t_}", p_, c_) for i, (t_, p_, c_) in enumerate(sets)]

    fig = S.plt.figure(figsize=(S.WIDTH_DOUBLE, height_mm * S.MM))
    w, x0 = 0.888 / (2 * len(sets)), 0.0
    AW = aw                                         # wide enough that mplot3d does not clip
    for j, (title, positions, reported) in enumerate(sets):
        hit = covered(building, positions)
        assert abs(100 * hit.mean() - reported) < 0.05, (title, 100 * hit.mean(), reported)
        length = M.final_tour(positions, M.MethodParameters())[1]
        for k, azim in enumerate(AZIMS):
            cxk = x0 + (2 * j + k + 0.5) * w + 0.012 * j
            ax = fig.add_axes((cxk - AW / 2, 0.06, AW, 0.95), projection="3d")   # wide and transparent:
            ax.set_facecolor("none")                                              # neighbours may overlap
            ax.patch.set_alpha(0)
            draw(ax, positions, ~hit[nearest], tri, nrm, azim, building.scene, mode, zoom)
            fig.text(cxk, 0.150, ("front", "back")[k], ha="center", va="top", fontsize=7, color="#555555")
        cx = x0 + (2 * j + 1) * w + 0.012 * j
        fig.text(cx, 0.965, title, ha="center", va="top", fontsize=8)
        fig.text(cx, 0.098, f"{len(positions)} viewpoints · coverage {100 * hit.mean():.1f}% · path {length:.0f} m",
                 ha="center", va="top", fontsize=7)
        print(f"{bld} {title}: {len(positions)} vp, coverage {100 * hit.mean():.2f}%, path {length:.1f} m")

    cax = fig.add_axes((0.935, 0.30, 0.011, 0.45))
    sm = S.plt.cm.ScalarMappable(cmap=CMAP, norm=S.plt.Normalize(0.08, 1.0))
    cb = fig.colorbar(sm, cax=cax, ticks=[0.08, 1.0])
    cb.ax.set_yticklabels(["start ▲", "end ■"], fontsize=7)
    cb.set_label("visiting order", fontsize=7, labelpad=2)
    cb.outline.set_linewidth(0.4)
    handles = [S.plt.Rectangle((0, 0), 1, 1, fc="#BEBEBE", ec="none", label="covered surface"),
               S.plt.Rectangle((0, 0), 1, 1, fc=GAP, ec="none", label="not covered by this solution"),
               S.plt.Line2D([], [], color=CMAP(0.5), lw=0.9, marker="o", ms=2.5, label="viewpoints and tour")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.47, 0.0),
               frameon=False, columnspacing=2.0)
    print("figure", S.save(fig, OUT, f"F_qualitative_{bld}_t{target}", final=True))


if __name__ == "__main__":
    main()                                               # Figure 4
