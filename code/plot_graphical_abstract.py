"""Graphical abstract.

Elsevier's general rules (elsevier.com/researcher/author/tools-and-resources/graphical-abstract):
one image, ratio 500 wide x 200 high, at least 1328 x 531 px at 300 dpi, Times/Arial/Courier/Symbol
large enough to survive reduction to a 200 px high window, all text inside the image, no heading
"graphical abstract", no unnecessary white space, reading left to right; TIFF, EPS, PDF or MS Office.
`check()` verifies the written files against these.

Everything drawn is data of one run (easy, 99% target, seed 42) and its matched comparator:
  1  start        the method's initial viewpoints on the building (uniform draw from the viewpoint space)
  2  motion       a slab of the same building, enlarged: every returned viewpoint with the TRACK it
                  followed, iteration by iteration, from where it started (or was re-inserted) to where
                  it ended, and the returned tour through them. The tracks come from re-running the
                  method with positions recorded (`tracked_run`); the re-run must reproduce the stored
                  final run's coverage and path or the script stops. A hollow marker shows where a track
                  starts: at an initial viewpoint or where prune-and-reinsert placed one
  3  result       the returned tour next to single-shell ("standard") greedy at the matched rung (first
                  rung at or above the method's total coverage; never trimmed), each with its length,
                  total coverage and coverage of the observable surface (as stored / as in the ladder)
  4  headline     range of the path change against single-shell greedy over the 24 cells, read from
                  tables/T2d_stop_corrected_rth05.csv (cell means), never typed
and a two-line title across the top (TITLE), since the graphical abstract is shown on its own.

    python plot_graphical_abstract.py          # -> rebuilt/generated/final/Graphical_abstract.{pdf,png,tif}
    python plot_graphical_abstract.py fresh    # re-run the tracked run and the renders instead of reading their caches
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from matplotlib.collections import LineCollection
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Rectangle

import analyse_results as A
import baselines as BL
import plot_style as S
import paths
import plot_viewpoint_space as V
import run_experiments as Q
import the_method as M

OUT = paths.GENERATED / "graphical_abstract"
CACHE = OUT / "cache"                        # ray-traced building renders (made once, then reused)
TRACKS = paths.RESULTS / "graphical_abstract"   # the tracked re-run of easy 99% seed 42 (stored result)
TABLE = paths.GENERATED / "tables" / "T2d_stop_corrected_rth05.csv"
W_MM, H_MM = 250.0, 100.0                    # 500 : 200
OURS, GREEDY, START, INK, MUTED = "#D9661F", "#1F4E79", "#6F6F6F", "#1E1E1E", "#5A5A5A"
FS, FS_NUM, FS_HEAD = 14, 15, 25             # points on the 250 mm canvas; nothing smaller than FS
TITLE = (("Refining viewpoint positions through joint optimisation:", 18, "bold", 95.4),   # text, pt, weight,
         ("shorter path with comparable or fewer viewpoints", 17, "normal", 89.0))       # height (mm)
P = M.MethodParameters()
LOOK_AZ, LOOK_EL = np.radians(35), np.radians(24)


def headline(column="Single-shell: Δ path (%)"):
    """Smallest and largest path reduction against a baseline over the cells (cell means)."""
    rows = list(csv.DictReader(open(TABLE, encoding="utf-8-sig")))
    v = [-float(r[column].split("±")[0].replace("−", "-")) for r in rows]
    return min(v), max(v), len(v), len({r["Building"] for r in rows})


# =============================================================================
# The run, with every viewpoint's position recorded per iteration
# =============================================================================
class Tracker(M.MovingViewpointPlanner):
    """The method unchanged; records the set after every iteration and which viewpoint is which.
    A viewpoint keeps its identity through refinement and through a prune it survives; a re-inserted
    one gets a new identity (its track starts where it was inserted)."""

    def refinement_sweep(self, positions, iteration):
        if not hasattr(self, "ids"):
            self.ids, self.next_id = np.arange(len(positions)), len(positions)
            self.states = [(0, positions.copy(), self.ids.copy())]
        return super().refinement_sweep(positions, iteration)

    def prune_and_reinsert(self, positions):
        out = super().prune_and_reinsert(positions)
        index = {np.ascontiguousarray(r, dtype=float).tobytes(): i for i, r in enumerate(positions)}
        ids = []
        for r in out:
            j = index.get(np.ascontiguousarray(r, dtype=float).tobytes())
            if j is None:
                ids.append(self.next_id)
                self.next_id += 1
            else:
                ids.append(int(self.ids[j]))
        self.ids = np.array(ids)
        return out

    def _iteration(self, positions, iteration, best, history):
        out = super()._iteration(positions, iteration, best, history)
        self.states.append((iteration + 1, out.copy(), self.ids.copy()))
        return out


def tracked_run(bld, target, seed, fresh=False, workers=5):
    """{'start': (n,3), 'final': (n,3), 'tracks': [array (k,3) per returned viewpoint]} for the stored final run."""
    stored = json.loads((paths.RESULTS / "final" / f"{bld}_t{target}_rth05_s{seed}.json").read_text())
    cache = TRACKS / f"tracks_{bld}_t{target}_s{seed}.json"
    if cache.exists() and not fresh:
        d = json.loads(cache.read_text())
    else:
        mesh_name, npts = Q.BUILDINGS[bld]
        known = M.MethodParameters.__dataclass_fields__     # stored runs may list switches the method no longer has
        params = M.MethodParameters(**{k: v for k, v in stored["parameters"].items() if k in known},
                                    worker_processes=workers)
        planner = Tracker(Q.DATA / mesh_name, npts, params, log=lambda *a: None)
        r = planner.run()
        assert abs(r["coverage_pct"] - stored["coverage_pct"]) < 1e-9 and abs(r["path_length_m"] - stored["path_length_m"]) < 1e-6, \
            ("tracked run does not reproduce final/", r["coverage_pct"], r["path_length_m"])
        states = [s for s in planner.states if s[0] <= r["best_iteration"]]
        _, pos, ids = states[-1]
        tracks = []
        for i, vid in enumerate(ids):
            t = [p[np.flatnonzero(j == vid)[0]] for _, p, j in states if vid in j]
            tracks.append(np.array(t).tolist())
        d = {"start": states[0][1].tolist(), "final": pos.tolist(), "tracks": tracks,
             "original": int(np.sum(ids < len(ids))), "coverage_pct": r["coverage_pct"], "path_length_m": r["path_length_m"],
             "best_iteration": r["best_iteration"], "start_coverage_pct": None}
        TRACKS.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(d))
    return ({"start": np.array(d["start"]), "final": np.array(d["final"]), "tracks": [np.array(t) for t in d["tracks"]],
             "original": d["original"]}, stored)


# =============================================================================
# Ray-traced building (plot_viewpoint_space's renderer) and occlusion-tested overlays
# =============================================================================
def camera(B, z0, z1, pad, h_px, ss):
    lo, hi = B.points.min(0), B.points.max(0)
    corners = np.array([[x, y, z] for x in (lo[0] - pad, hi[0] + pad) for y in (lo[1] - pad, hi[1] + pad) for z in (z0, z1)])
    look = np.array([np.sin(LOOK_AZ) * np.cos(LOOK_EL), -np.cos(LOOK_AZ) * np.cos(LOOK_EL), np.sin(LOOK_EL)])
    centre = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (z0 + z1)])
    cam = V.PinholeCamera.fit(look, centre, 4.0 * (hi[2] - lo[2]), corners, h_px * ss)
    cam.w -= cam.w % ss
    return cam


def render(B, cam, ss, name, fresh, with_ground=True):
    f = CACHE / f"{name}.npy"
    if f.exists() and not fresh:
        return np.load(f)
    lo, hi = B.points.min(0), B.points.max(0)
    light = -0.55 * cam.r + 0.45 * cam.u - 0.70 * cam.f + np.array([0, 0, 0.6])
    ground = ((0.5 * (lo + hi))[:2], 0.5 * (hi - lo)[:2] + P.nominal_viewing_distance_m + 4.5) if with_ground \
        else ((0.5 * (lo + hi))[:2], np.zeros(2))
    img = V.render_building(B, cam, light, [], ground=ground)
    h, w = img.shape[:2]
    img = img.reshape(h // ss, ss, w // ss, ss, 3).mean(axis=(1, 3))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, img)
    return img


class Overlay:
    """Draws 3-D points and lines on an image axis, hiding what the building occludes."""

    def __init__(self, ax, B, cam, ss, img, box=None):
        self.ax, self.B, self.cam, self.ss = ax, B, cam, ss
        self.box = box or (0, img.shape[0], 0, img.shape[1])
        ax.imshow(img[self.box[0]:self.box[1], self.box[2]:self.box[3]], interpolation="lanczos", aspect="auto")
        ax.set_xlim(-0.5, self.box[3] - self.box[2] - 0.5)
        ax.set_ylim(self.box[1] - self.box[0] - 0.5, -0.5)
        ax.set_axis_off()

    def xy(self, q):
        x, y, _ = self.cam.project(q)
        return np.c_[x / self.ss - 0.5 - self.box[2], y / self.ss - 0.5 - self.box[0]]

    def seen(self, q):
        d = self.cam.eye - q
        L = np.linalg.norm(d, axis=1)
        d = d / L[:, None]
        rays = np.hstack([q + 0.05 * d, d]).astype(np.float32)
        return self.B.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy() >= L - 0.05

    def polyline(self, p, colour, lw, hidden_alpha=0.0, step=0.5, zorder=3, alpha=1.0):
        front, back = [], []
        for a, b in zip(p[:-1], p[1:]):
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
            q = a + np.linspace(0, 1, n)[:, None] * (b - a)
            ok, xy = self.seen(q), self.xy(q)
            for i in range(n - 1):
                (front if ok[i] and ok[i + 1] else back).append(xy[i:i + 2])
        if hidden_alpha > 0 and back:
            self.ax.add_collection(LineCollection(back, colors=colour, lw=lw * 0.8, alpha=hidden_alpha, capstyle="round", zorder=zorder - 0.1))
        if front:
            self.ax.add_collection(LineCollection(front, colors=colour, lw=lw, alpha=alpha, capstyle="round", joinstyle="round", zorder=zorder))

    def points(self, p, **kw):
        ok = self.seen(p)
        xy = self.xy(p[ok])
        self.ax.plot(xy[:, 0], xy[:, 1], ls="none", **kw)
        return ok


def crop_box(img, margin=0.012):
    ink = (img < 0.985).any(axis=2)
    r, c = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    m = int(margin * img.shape[0])
    return max(r[0] - m, 0), min(r[-1] + m + 1, img.shape[0]), max(c[0] - m, 0), min(c[-1] + m + 1, img.shape[1])


# =============================================================================
# The figure
# =============================================================================
def text_mm(fig, text, **kw):
    """Width of a text in mm on this figure."""
    t = fig.text(0, 0, text, **kw)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4
    t.remove()
    return w


def main(bld="easy", target=99, seed=42, h_px=1400, ss=2, slab=(72.0, 104.0), fresh=False):
    """Writes Graphical_abstract.{pdf,png,tif} to the submission set (plot_style.FINAL_DIR) and two reduced-size
    check images to OUT."""
    S.apply()
    lo_pct, hi_pct, n_cells, n_bld = headline()
    B, mesh, pts, nrm, cand, reason = V.load(bld)
    run, stored = tracked_run(bld, target, seed, fresh)
    tour = lambda p: p[M.final_tour(p, P)[0]]
    cover = lambda p: 100.0 * np.count_nonzero(np.bincount(np.concatenate([B.visible(c) for c in p]), minlength=len(B.points))) / len(B.points)
    rung = next(r for r in A.ladder(bld, "ss") if r["coverage_pct"] >= stored["coverage_pct"])
    greedy = BL.prefix(A._picks(bld, "ss"), rung["budget"])[0]
    g_len = M.final_tour(greedy, P)[1]
    assert abs(g_len - rung["path_length_m"]) < 1e-6
    start_cov = cover(run["start"])
    moved = np.array([np.linalg.norm(t[-1] - t[0]) for t in run["tracks"]])
    print(f"tracks: {len(moved)} viewpoints, {run['original']} never replaced; start-to-end distance median {np.median(moved):.2f} m, "
          f"90th percentile {np.percentile(moved, 90):.2f} m; start coverage {start_cov:.2f}%")
    print(f"ours {len(run['final'])} vp {stored['coverage_pct']:.2f}% (observable {stored['coverage_pct_observable']:.2f}%) "
          f"{stored['path_length_m']:.1f} m | single-shell rung {rung['budget']} {rung['coverage_pct']:.2f}% "
          f"(observable {rung['coverage_pct_observable']:.2f}%) {g_len:.1f} m ({100 * (stored['path_length_m'] / g_len - 1):+.2f}%)")

    hi_z = B.points[:, 2].max()
    pad = P.nominal_viewing_distance_m + 0.5
    cam_t = camera(B, 0.0, hi_z + pad, pad, h_px, ss)
    img_t = render(B, cam_t, ss, f"tower_{bld}_{h_px}", fresh)
    box = crop_box(img_t)
    cam_z = camera(B, slab[0], slab[1], pad + 1.0, h_px, ss)
    img_z = render(B, cam_z, ss, f"slab_{bld}_{slab[0]:.0f}_{slab[1]:.0f}_{h_px}", fresh, with_ground=False)

    fig = S.plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM))
    fx, fy = (lambda x: x / W_MM), (lambda y: y / H_MM)
    y_lo, y_hi = 19.5, 73.0                                         # pictures; the title and column titles above,
                                                                    # three caption rows below
    row_a, row_b, row_c = 14.6, 9.3, 4.0
    th = y_hi - y_lo
    tw = th * (box[3] - box[2]) / (box[1] - box[0])                 # tower width at that height
    zw = th * img_z.shape[1] / img_z.shape[0]                       # slab panel width
    head_w = text_mm(fig, f"{lo_pct:.1f}–{hi_pct:.1f}%", fontsize=FS_HEAD, fontweight="bold")
    m = 3.0
    cell_s = max(tw, text_mm(fig, f"{start_cov:.0f}% covered", fontsize=FS)) + 3.0   # the caption fits its column
    obs = "({:.1f}% of observable)".format
    cap_w = max(text_mm(fig, obs(v), fontsize=FS) for v in (stored["coverage_pct_observable"], rung["coverage_pct_observable"]))
    cell_r = cap_w + 3.0                                            # distance between the two result towers: their captions
    side = (cell_r - tw) / 2                                        # must not touch. A caption may run past its tower on the
    free = W_MM - 2 * m - cell_s - zw - 2 * tw - 2 * side - head_w  # outer side: nothing else is on the caption rows there
    assert free > 12.0, ("no room", free)
    g, arrow, g_head = 0.20 * free, 0.44 * free, 0.36 * free         # start|motion, motion|ours (holds the arrow), greedy|headline
    x_start = m
    x_zoom = x_start + cell_s + g
    x_ours = x_zoom + zw + arrow - side
    x_greedy = x_ours + cell_r
    x_head = x_greedy + side + tw + g_head
    assert x_greedy + cell_r / 2 + cap_w / 2 < W_MM - 1.0 and x_head + head_w <= W_MM - m + 0.01
    print(f"layout: tower {tw:.1f} mm, slab panel {zw:.1f} x {th:.1f} mm, caption {cap_w:.1f} mm, towers {cell_r:.1f} mm apart, "
          f"headline {head_w:.1f} mm, gaps {g:.1f} / {arrow:.1f} / {g_head:.1f} mm")

    def tower_axes(x, cell):
        return fig.add_axes((fx(x + (cell - tw) / 2), fy(y_lo), fx(tw), fy(th)))

    # 1 start
    o1 = Overlay(tower_axes(x_start, cell_s), B, cam_t, ss, img_t, box)
    o1.points(run["start"], marker="o", ms=2.3, mfc="white", mec=START, mew=0.7, zorder=4)
    lo, hi = B.points.min(0), B.points.max(0)
    c8 = o1.xy(np.array([[x, y, z] for x in (lo[0] - pad, hi[0] + pad) for y in (lo[1] - pad, hi[1] + pad) for z in slab]))
    zx0, zx1 = max(c8[:, 0].min(), 0), min(c8[:, 0].max(), box[3] - box[2] - 1)
    zy0, zy1 = c8[:, 1].min(), c8[:, 1].max()
    o1.ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fc="none", ec=INK, lw=0.9, zorder=6))
    # 2 motion
    axz = fig.add_axes((fx(x_zoom), fy(y_lo), fx(zw), fy(th)))
    oz = Overlay(axz, B, cam_z, ss, img_z)
    oz.polyline(tour(run["final"]), OURS, 1.6, hidden_alpha=0.0, zorder=3, alpha=0.95)
    starts = np.array([t[0] for t in run["tracks"]])
    # A viewpoint of the initial set is present at every recorded iteration, so its track is the longest;
    # matching start positions instead misclassifies a re-insertion that lands on an initial position.
    full = max(len(t) for t in run["tracks"])
    reins = np.array([len(t) < full for t in run["tracks"]])
    assert int((~reins).sum()) == run["original"], (int((~reins).sum()), run["original"])
    print(f"motion panel: {int((~reins).sum())} tracks from the initial set, {int(reins.sum())} from re-insertion")
    for t in run["tracks"]:
        if len(t) > 1 and np.linalg.norm(t[-1] - t[0]) > 0.05:
            oz.polyline(t, INK, 1.5, step=0.25, zorder=4, alpha=0.9)
    oz.points(starts, marker="o", ms=4.6, mfc="white", mec=INK, mew=1.0, zorder=5)   # initial or re-inserted
    oz.points(run["final"], marker="o", ms=6.2, mfc=OURS, mec="white", mew=0.8, zorder=6)
    axz.set_axis_on()
    axz.set_xticks([])
    axz.set_yticks([])
    for sp in axz.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.9)
        sp.set_color(INK)
    for ya, yb in ((zy0, 1.0), (zy1, 0.0)):
        fig.add_artist(ConnectionPatch(xyA=(zx1, ya), coordsA=o1.ax.transData, xyB=(0.0, yb), coordsB=axz.transAxes,
                                       color=INK, lw=0.6, alpha=0.6))
    # 3 result: ours and standard greedy
    o3 = Overlay(tower_axes(x_ours, cell_r), B, cam_t, ss, img_t, box)
    o3.polyline(tour(run["final"]), OURS, 1.4, hidden_alpha=0.28)
    o4 = Overlay(tower_axes(x_greedy, cell_r), B, cam_t, ss, img_t, box)
    o4.polyline(tour(greedy), GREEDY, 1.4, hidden_alpha=0.28)

    title = dict(fontsize=FS, color=INK, ha="center", va="center", linespacing=1.05)
    ty = 79.0
    for text, size, weight, yy in TITLE:
        fig.text(0.5, fy(yy), text, fontsize=size, fontweight=weight, color=INK, ha="center", va="center")
        assert text_mm(fig, text, fontsize=size, fontweight=weight) < W_MM - 2 * m, ("title too wide", text)
    fig.text(fx(x_start + cell_s / 2), fy(ty), "Initial\nviewpoints", **title)
    fig.text(fx(x_zoom + zw / 2), fy(ty), "Viewpoints move; low-contribution\nones are pruned and re-inserted", **title)
    fig.text(fx(x_ours + cell_r / 2), fy(ty), "Moving\nviewpoints", **{**title, "color": OURS, "fontweight": "bold"})
    fig.text(fx(x_greedy + cell_r / 2), fy(ty), "Standard\ngreedy", **{**title, "color": GREEDY, "fontweight": "bold"})
    cap = dict(fontsize=FS, ha="center", va="center", color=MUTED)
    num = dict(fontsize=FS_NUM, ha="center", va="center", fontweight="bold")
    metres = lambda v: f"{v:,.0f} m".replace(",", " ")
    fig.text(fx(x_start + cell_s / 2), fy(row_a), f"{start_cov:.0f}% covered", **cap)
    for x, colour, length, r in ((x_ours, OURS, stored["path_length_m"], stored), (x_greedy, GREEDY, g_len, rung)):
        fig.text(fx(x + cell_r / 2), fy(row_a), metres(length), color=colour, **num)
        fig.text(fx(x + cell_r / 2), fy(row_b), f"{r['coverage_pct']:.1f}% covered", **cap)
        fig.text(fx(x + cell_r / 2), fy(row_c), obs(r["coverage_pct_observable"]), **cap)
    # legend of the motion panel, drawn by hand: two rows if one is too wide, using the caption rows that are
    # empty under this panel
    items = [("start or re-inserted", 2.4), ("track", 8.5), ("final", 2.8)]
    one_row = sum(hw + 1.6 + text_mm(fig, lab, fontsize=FS) for lab, hw in items) + 6.0 * (len(items) - 1)
    rows = [items] if one_row <= zw else [items[:1], items[1:]]
    y_rows = [row_a, row_b][:len(rows)]
    axl = fig.add_axes((fx(x_zoom), fy(y_rows[-1] - 3.0), fx(zw), fy(y_rows[0] - y_rows[-1] + 6.0)))
    axl.set_xlim(0, zw)
    axl.set_ylim(y_rows[-1] - 3.0, y_rows[0] + 3.0)
    axl.set_axis_off()
    gap = 6.0
    for row, yy in zip(rows, y_rows):
        widths = [hw + 1.6 + text_mm(fig, lab, fontsize=FS) for lab, hw in row]
        x = (zw - sum(widths) - gap * (len(row) - 1)) / 2
        assert x >= 0, ("legend wider than the motion panel", x)
        for (lab, hw), wd in zip(row, widths):
            if lab.startswith("start"):
                axl.plot(x + hw / 2, yy, "o", mfc="white", ms=4.6, mec=INK, mew=1.0)
            elif lab == "final":
                axl.plot(x + hw / 2, yy, "o", ms=6.2, mfc=OURS, mec="white", mew=0.8)
            else:
                axl.plot([x, x + hw], [yy, yy], color=INK, lw=1.5, alpha=0.9, solid_capstyle="round")
            axl.text(x + hw + 1.6, yy, lab, fontsize=FS, color=INK, ha="left", va="center")
            x += wd + gap
    ax0 = x_zoom + zw + 1.8
    ax1_ = x_ours + side - 1.2
    arrow_y = 0.5 * (y_lo + y_hi) - 0.75
    fig.add_artist(FancyArrowPatch((fx(ax0), fy(arrow_y)), (fx(ax1_), fy(arrow_y)), arrowstyle="-|>", mutation_scale=13, lw=1.2,
                                   color=MUTED, transform=fig.transFigure))
    # 4 headline, centred on the pictures
    mid = 0.5 * (y_lo + y_hi)
    fig.text(fx(x_head), fy(mid + 12.5), f"{lo_pct:.1f}–{hi_pct:.1f}%", fontsize=FS_HEAD, color=INK, ha="left", va="center", fontweight="bold")
    fig.text(fx(x_head), fy(mid - 7.0), "shorter path than\nstandard greedy\nat equal coverage,\nsix buildings", fontsize=FS, color=INK,
             ha="left", va="center", linespacing=1.25)

    min_pt = min(t.get_fontsize() for t in fig.findobj(S.plt.Text) if t.get_text().strip())
    OUT.mkdir(parents=True, exist_ok=True)
    stem = Path(S.FINAL_DIR).resolve() / "Graphical_abstract"
    stem.parent.mkdir(parents=True, exist_ok=True)
    tag = "final"
    fig.savefig(f"{stem}.pdf", dpi=600)
    fig.savefig(f"{stem}.png", dpi=600)
    S.plt.close(fig)
    from PIL import Image
    with Image.open(f"{stem}.png") as im:
        rgb = im.convert("RGB")
    rgb.save(f"{stem}.png", dpi=(600, 600))
    rgb.save(f"{stem}.tif", dpi=(600, 600), compression="tiff_lzw")
    rgb.resize((1328, 531), Image.LANCZOS).save(OUT / f"{tag}_check_minimum_1328x531.png", dpi=(300, 300))
    rgb.resize((500, 200), Image.LANCZOS).save(OUT / f"{tag}_check_sciencedirect_500x200.png")
    print(f"headline {lo_pct:.2f}-{hi_pct:.2f}% over {n_cells} cells, {n_bld} buildings")
    check(stem, min_pt)


def check(stem, min_pt):
    """The written files against Elsevier's general graphical-abstract rules."""
    import re
    from PIL import Image
    print(f"CHECK {Path(stem).name}")
    for ext in ("tif", "png"):
        with Image.open(f"{stem}.{ext}") as im:
            w, h, dpi, mode = im.size[0], im.size[1], im.info.get("dpi"), im.mode
        print(f"  {ext}: {w} x {h} px ({'OK' if w >= 1328 and h >= 531 else 'TOO SMALL'}: minimum 1328 x 531), ratio {w / h:.4f} "
              f"({'OK' if abs(w / h - 2.5) < 0.005 else 'NOT 500:200'}), dpi {float(dpi[0]):.0f} ({'OK' if dpi and min(dpi) >= 299 else 'CHECK'}: minimum 300), "
              f"mode {mode}, {Path(f'{stem}.{ext}').stat().st_size / 1e6:.1f} MB; prints at {w / float(dpi[0]) * 25.4:.0f} x {h / float(dpi[1]) * 25.4:.0f} mm")
    raw = Path(f"{stem}.pdf").read_bytes()
    fonts = sorted({f.decode() for f in re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-,]+)", raw)})
    box = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", raw)
    wpt, hpt = float(box.group(3)), float(box.group(4))
    print(f"  pdf: page {wpt / 72 * 25.4:.0f} x {hpt / 72 * 25.4:.0f} mm, ratio {wpt / hpt:.4f}, fonts: {', '.join(fonts) or 'none found'} "
          f"({'OK' if fonts and all('Arial' in f for f in fonts) else 'CHECK'})")
    print(f"  smallest text {min_pt:.0f} pt on the 250 mm canvas -> {min_pt / 72 * 25.4 * 500 / 250:.1f} px font size in the 500 x 200 px window")


if __name__ == "__main__":
    main(fresh="fresh" in sys.argv[1:])                  # "fresh": re-run the tracked run instead of reading its cache
