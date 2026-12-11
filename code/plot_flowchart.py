"""Method flowchart (Figure 1).

Drawn at its printed size, one column (90 mm) wide, Arial 7 pt, so the text is 7 pt on the page.
Every label is in LABELS below: edit the wording or the section / equation numbers there and
re-run; the layout adapts to the number of text lines in each box.

Output (rebuilt/generated/final/F_flowchart.*):
  .svg  vector, for Word (Insert > Pictures accepts SVG; Word cannot insert a PDF as a picture)
  .pdf  vector
  .png / .tif  1000 dpi raster

    python plot_flowchart.py
"""
from __future__ import annotations

import os

import matplotlib.patches as mp

import paths as P
import plot_style as S

# ---- every label, in flow order (\n = line break; $\mathbf{v}_j$ = bold v_j) -----------------------
V = r"$\mathbf{v}_j$"
LABELS = {
    "start":   "Building point cloud generation\n(Section 3.1)",
    "init":    "Sample the initial viewpoints\nfrom the viewpoint space (Section 3.2)",
    "group":   f"Local refinement,\nfor each viewpoint {V}",
    "frame":   "Compute the surface normal and tangent\nplane from the covariance (Section 4.1)",
    "propose": f"Draw $k$ proposals from the anisotropic\nGaussian centred at {V} (Section 4.2)",
    "score":   f"Score the proposals by Eq. (12)\nand move {V} (Section 3.3)",
    "prune":   "Periodically prune the lowest-contribution viewpoints\nand re-insert by Eq. (18) (Section 4.3)",
    "tour":    "Replan the tour (nearest neighbour + 2-opt)",
    "stop":    "Stopping rule met?\n(Algorithm 1)",
    "stop_ref": "",                 # e.g. "(Section 4.4)": printed beside the decision when given
    "end":     "Best-coverage viewpoint set and path",
    "yes": "Yes", "no": "No",
}

MM = S.MM
W = 90.0                            # figure width (mm): one column
FS = 7.0                            # font size (pt)
LINE = 3.1                          # mm per text line at 7 pt
PAD = 2.0                           # mm of box above and below the text
GAP = 3.6                           # mm of arrow between boxes
BOX_W = 70.0                        # mm
CX = 47.0                           # box centre x (mm); the loop runs down the left margin
LOOP_X = 4.0
LW = 0.6                            # line width (pt)
OUT = str(P.GENERATED / "figures")


def lines(key):
    return LABELS[key].count("\n") + 1


def main():
    S.apply()
    # ---- vertical layout, top to bottom, in mm --------------------------------------------------------
    h = lambda key: lines(key) * LINE + 2 * PAD
    order = ["start", "init", "frame", "propose", "score", "prune", "tour", "stop", "end"]
    heights = {k: h(k) for k in order}
    heights["stop"] = lines("stop") * LINE + 7.0               # the diamond needs more height than a box
    group_top_pad = lines("group") * LINE + 1.8                 # room for the group label inside the dashed box
    group_bot_pad = 2.2
    y, top = {}, 2.0
    cur = top
    for k in order:
        if k == "frame":
            cur += group_top_pad - GAP + 2.0                   # the dashed box starts 2 mm below the arrow's start
        y[k] = cur
        cur += heights[k] + GAP
        if k == "score":
            cur += group_bot_pad
    total = cur - GAP + 2.0
    fig = S.plt.figure(figsize=(W * MM, total * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(total, 0)                                      # y down, in mm
    ax.set_axis_off()

    def box(k, rounded=False):
        x0, y0, hh = CX - BOX_W / 2, y[k], heights[k]
        if rounded:
            p = mp.FancyBboxPatch((x0, y0), BOX_W, hh, boxstyle="round,pad=0,rounding_size=2.2", fc="white",
                                  ec="black", lw=LW)
        else:
            p = mp.Rectangle((x0, y0), BOX_W, hh, fc="white", ec="black", lw=LW)
        ax.add_patch(p)
        ax.text(CX, y0 + hh / 2, LABELS[k], ha="center", va="center", fontsize=FS, linespacing=1.25)

    def arrow(y0, y1, x=CX):
        ax.annotate("", xy=(x, y1), xytext=(x, y0),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", lw=LW, color="black",
                                    shrinkA=0, shrinkB=0))

    box("start", rounded=True)
    for k in ("init", "frame", "propose", "score", "prune", "tour"):
        box(k)
    box("end", rounded=True)
    # decision diamond
    dy, dh, dw = y["stop"], heights["stop"], 52.0
    diamond = [(CX, dy), (CX + dw / 2, dy + dh / 2), (CX, dy + dh), (CX - dw / 2, dy + dh / 2)]
    ax.add_patch(mp.Polygon(diamond, closed=True, fc="white", ec="black", lw=LW))
    ax.text(CX, dy + dh / 2, LABELS["stop"], ha="center", va="center", fontsize=FS, linespacing=1.2)
    if LABELS["stop_ref"]:
        ax.text(CX + dw / 2 + 1.5, dy + dh / 2, LABELS["stop_ref"], ha="left", va="center", fontsize=FS)
    # the dashed local-refinement group; its label sits top-left, clear of the incoming arrow
    gx0, gx1 = CX - BOX_W / 2 - 3.0, CX + BOX_W / 2 + 3.0
    gy0 = y["frame"] - group_top_pad
    gy1 = y["score"] + heights["score"] + group_bot_pad
    ax.add_patch(mp.Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, fc="none", ec="black", lw=LW, ls=(0, (3, 2))))
    ax.text(gx0 + 1.5, gy0 + 1.2, LABELS["group"], ha="left", va="top", fontsize=FS, style="italic",
            linespacing=1.2)
    # straight-down arrows
    seq = ["start", "init", "frame", "propose", "score", "prune", "tour", "stop", "end"]
    for a, b in zip(seq[:-1], seq[1:]):
        arrow(y[a] + heights[a], y[b])
    ax.text(CX + 1.2, y["stop"] + heights["stop"] + GAP / 2, LABELS["yes"], ha="left", va="center", fontsize=FS)
    # the loop: from the diamond's left corner, down the margin, back into the first refinement step
    lx, ly = CX - dw / 2, dy + dh / 2
    fy = y["frame"] + heights["frame"] / 2
    ax.plot([lx, LOOP_X, LOOP_X, CX - BOX_W / 2 - 4.0], [ly, ly, fy, fy], color="black", lw=LW,
            solid_joinstyle="miter")
    ax.annotate("", xy=(CX - BOX_W / 2, fy), xytext=(CX - BOX_W / 2 - 4.2, fy),
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", lw=LW, color="black",
                                shrinkA=0, shrinkB=0))
    ax.text(lx - 1.0, ly - 0.8, LABELS["no"], ha="right", va="bottom", fontsize=FS)
    print(f"flowchart: {W:.0f} x {total:.0f} mm")
    os.makedirs(S.FINAL_DIR, exist_ok=True)               # Word cannot insert a PDF as a picture; SVG it can
    fig.savefig(os.path.join(S.FINAL_DIR, "F_flowchart.svg"))
    S.save(fig, OUT, "F_flowchart", final=True)


if __name__ == "__main__":
    main()
