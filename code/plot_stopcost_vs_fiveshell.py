"""Stop-included path against five-shell greedy as a function of the stop cost c (Figure 6).

For each of the 24 cells (6 buildings x 4 targets) and each set S, from CELL MEANS over seeds 42/43/44:

    D_S(c) = 100 * ((P_S + c N_S) / (P_5 + c N_5) - 1)

P = path (m), N = viewpoints, P_5 / N_5 = five-shell greedy at the rung matched to the same method run (first rung at
or above its total coverage). Path-aware greedy (theta_p = 0.5, 1.0) is trimmed and matched to the method's theta_r = 0.5
runs, as in every table. Lines: mean of D over the 24 cells; bands: min-max of D over the 24 cells (opaque tints with an
edge line, so overlapping bands stay legible). Open circles: break-even c, where the mean line crosses zero.

Not drawn: the method at theta_r = 0. Its comparator is a larger five-shell rung in all 24 cells (+3 to +30 viewpoints,
because its coverage is higher), so at large c its line drops below theta_r = 0.5's although its path is longer in every
cell; it would read as a better path. The candidate-free arm exists only for Easy and Mushroom at 90 and 98%.

    python plot_stopcost_vs_fiveshell.py
"""
from __future__ import annotations

import csv

import numpy as np

import paths as P
import plot_style as S

OUT = P.GENERATED / "figures"
STEM = "F_stopcost_vs_fiveshell"
C = np.linspace(0, 20, 201)
DARK = "#333333"
SETS = {   # key: (legend label, line colour, linestyle, band tint), drawn in this order (method last, on top)
    "pa10": ("Path-aware greedy θ$_p$ = 1.0 (trimmed)", "#8C8C8C", (0, (5, 1.5)), "#EFEFEF"),
    "pa05": ("Path-aware greedy θ$_p$ = 0.5 (trimmed)", "#2E2E2E", "-.", "#DCDCDC"),
    "rth05": ("MANTLE, θ$_r$ = 0.5", "#2C6FB7", "-", "#D6E3F3"),
}


def cell_terms():
    """{set: [(P, N, P5, N5) per cell]}, cell means over the three seeds."""
    rows = list(csv.DictReader(open(P.ANALYSIS / "final_runs.csv")))
    f = float
    out = {k: [] for k in SETS}
    for b, t in sorted({(r["building"], r["target"]) for r in rows}):
        rs = [r for r in rows if r["building"] == b and r["target"] == t and r["arm"] == "rth05"]
        assert len(rs) == 3
        p5 = np.mean([f(r["path_m"]) / (1 + f(r["ms_adv"]) / 100) for r in rs])
        n5 = np.mean([f(r["ms_rung"]) for r in rs])
        out["rth05"].append((np.mean([f(r["path_m"]) for r in rs]), np.mean([f(r["viewpoints"]) for r in rs]), p5, n5))
        for k in ("pa05", "pa10"):
            out[k].append((np.mean([f(r["path_m"]) / (1 + f(r[f"{k}_trim_adv"]) / 100) for r in rs]),
                           np.mean([f(r[f"{k}_trim_n"]) for r in rs]), p5, n5))
    assert all(len(v) == 24 for v in out.values())
    return out


def main():
    terms = cell_terms()
    curves = {k: np.array([100 * ((p + C * n) / (p5 + C * n5) - 1) for p, n, p5, n5 in v]) for k, v in terms.items()}
    S.apply()
    fig, ax = S.plt.subplots(figsize=(S.WIDTH_SINGLE, 80 * S.MM))
    ax.axhline(0, color="#000000", lw=0.7, zorder=3)
    ax.axvline(10, **S.GUIDE, zorder=3)
    for k, (_, colour, _, tint) in SETS.items():                       # bands: opaque, so overlaps do not blend
        y = curves[k]
        ax.fill_between(C, y.min(0), y.max(0), color=tint, lw=0, zorder=1)
    for k, (_, colour, _, _) in SETS.items():                          # band edges on top of every fill
        y = curves[k]
        for e in (y.min(0), y.max(0)):
            ax.plot(C, e, color=colour, lw=0.35, alpha=0.7, zorder=2)
    rows, handles = [], {}
    for k, (label, colour, ls, _) in SETS.items():
        y = curves[k]
        m = y.mean(0)
        handles[k] = ax.plot(C, m, color=colour, ls=ls, lw=1.2, label=label, zorder=4)[0]
        cross = np.flatnonzero(np.diff(np.sign(m)) != 0)
        if len(cross):
            i = cross[0]
            c0 = C[i] - m[i] * (C[i + 1] - C[i]) / (m[i + 1] - m[i])
            ax.plot([c0], [0], marker="o", ms=3.4, mfc="white", mec=colour, mew=0.9, zorder=6)
            # labels sit in the empty pockets above zero (between the bands), joined to the marker by a leader
            where = (c0 + 1.3, 2.4, "left") if k == "pa10" else (c0, 5.0, "center")
            ax.annotate(f"{c0:.1f} m", (c0, 0), xytext=where[:2], fontsize=6.5, color=DARK, ha=where[2],
                        va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=DARK, shrinkA=1, shrinkB=2.5),
                        zorder=6)
            print(f"{k}: break-even c = {c0:.2f} m")
        for j in range(0, len(C), 10):
            rows.append({"set": k, "c_m": int(round(C[j])), "mean_pct": round(float(m[j]), 3),
                         "min_pct": round(float(y.min(0)[j]), 3), "max_pct": round(float(y.max(0)[j]), 3)})
    handles["be"] = ax.plot([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=DARK, mew=0.9,
                            label="Break-even c")[0]
    ax.text(10, 0.02, " c = 10 m", transform=ax.get_xaxis_transform(), fontsize=6.5, color=DARK, ha="left", va="bottom")
    ax.text(0.015, 0.985, "↑ longer than five-shell", transform=ax.transAxes, fontsize=6, color="#555555",
            ha="left", va="top", zorder=6)                              # sign cue, in the two empty corners
    ax.text(0.015, 0.015, "↓ shorter", transform=ax.transAxes, fontsize=6, color="#555555", ha="left", va="bottom",
            zorder=6)
    ax.set_xlim(0, 20)
    lo = min(curves[k].min() for k in SETS)
    ax.set_ylim(lo - 3.5, max(curves[k].max() for k in SETS) + 3.5)    # room for the corner cues
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel("Stop cost c (m per viewpoint)")
    ax.set_ylabel("Stop-included path vs\nfive-shell greedy (%)")
    S.tidy(ax)
    order = [handles["rth05"], handles["be"], handles["pa05"], handles["pa10"]]   # columns: method | path-aware
    fig.legend(handles=order, labels=[h.get_label() for h in order], loc="lower center", ncol=2, fontsize=6.5,
               frameon=False, handlelength=2.4, columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.12, 1, 1), pad=0.3)
    print("figure", S.save(fig, OUT, STEM, final=True))
    with open(OUT / f"{STEM}_data.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
