"""Section 5.4 convergence figure: the two operators as a process (Figure 7).

Mushroom, 98% target, seeds 42/43/44, four arms of the component ablation: the
method at theta_r = 0.5 and at theta_r = 0, refinement alone (prune off) and
prune-and-reinsert alone (refinement off, theta_r = 0.5). Prune-and-reinsert
is deterministic; its seed band is the spread of the random initial sets
(the_method.py, np.random.choice at the run's seed).
  (a) total coverage against iteration,
  (b) path length of the current set against iteration,
      both as the mean over seeds (line) and the seed range (band), iterations
      0 (the initial set) to T = 20; extension blocks are not drawn. Grey lines:
      prune-and-reinsert iterations.
  (c) where each arm ends: the returned set (mean +- sd over seeds, the numbers
      of Table 3) against greedy at equal coverage. This is the only panel that
      compares path across arms; (b) shows what each operator does to its own
      path, not which arm is better, since the arms end at different coverage.
Data: results/trace/ (record_trace re-runs, identical to the
stored final/ and ablations/ runs) and the trimmed ladders used by Table 2.

    python plot_convergence.py
"""
from __future__ import annotations

import json

import numpy as np

import analyse_results as A
import paths as P
import plot_style as S
from paper_tables import STYLE, BASE, read_csv

OUT = P.GENERATED / "figures"
BLD, T, SEEDS, ITER = "mushroom", 98, (42, 43, 44), 20
ARMS = {"rth05": ("MANTLE, θ$_r$ = 0.5", "#2C6FB7", "-", "o"),
        "rth0": ("MANTLE, θ$_r$ = 0", "#2C6FB7", (0, (2.5, 1.5)), "o"),
        "a1_refine_only": ("Refinement alone", "#000000", (0, (4, 1.5)), "s"),
        "a1_prune_only_rth05": ("Prune-and-reinsert alone", "#9A9A9A", "-", "^")}
FILLED = ("rth05",)                                # theta_r = 0 drawn open
LABEL_AT = {"rth05": (0.15, -0.04, "left"), "rth0": (0.15, -0.075, "left"),
            "a1_refine_only": (0.12, -0.11, "left"), "a1_prune_only_rth05": (-1.95, 0.16, "left")}


def load(arm, seed):
    d = json.loads((P.RESULTS / "trace" / f"{BLD}_t{T}_{arm}_s{seed}.json").read_text())
    h = {x["iteration"]: x for x in d["history"]}
    cov = [d["initial"]["coverage_pct"]] + [h[i]["coverage_pct"] for i in range(1, ITER + 1)]
    path = [d["initial"]["path_length_m"]] + [h[i]["path_length_m"] for i in range(1, ITER + 1)]
    pruned = [i for i in range(1, ITER + 1) if h[i]["pruned"]]
    return np.array(cov), np.array(path) / 1000, pruned, (d["coverage_pct"], d["path_length_m"] / 1000)


def main():
    S.apply()
    fig, (ax, px, bx) = S.plt.subplots(1, 3, figsize=(S.WIDTH_DOUBLE, 68 * S.MM),
                                       gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    it = np.arange(ITER + 1)
    prunes = set()
    for arm, (label, colour, ls, mk) in ARMS.items():
        runs = [load(arm, s) for s in SEEDS]
        cov = np.array([r[0] for r in runs])
        path = np.array([r[1] for r in runs])
        end = np.array([r[3] for r in runs])
        prunes |= set(runs[0][2])
        for a, y in ((ax, cov), (px, path)):
            a.fill_between(it, y.min(0), y.max(0), color=colour, alpha=0.18, lw=0)
            a.plot(it, y.mean(0), color=colour, ls=ls, lw=1.1, label=label)
        m, sd = end.mean(0), end.std(0, ddof=1)
        bx.errorbar(m[0], m[1], xerr=sd[0], yerr=sd[1], color=colour, marker=mk, ms=4.5,
                    mfc=colour if arm in FILLED else "white", mec=colour, mew=1.0, lw=0.9, capsize=1.8,
                    zorder=6, ls="none")
        dx, dy, ha = LABEL_AT[arm]
        bx.text(m[0] + dx, m[1] + dy, label.replace("Prune-and-reinsert ", "Prune-and-reinsert\n"), fontsize=7,
                color="#555555" if colour == "#9A9A9A" else colour, ha=ha, va="center", zorder=7)
        print(f"{label:<26} returned cov {m[0]:.2f} +- {sd[0]:.2f}, path {1000 * m[1]:.0f} +- {1000 * sd[1]:.0f} m"
              f" | it0 path {1000 * path[:, 0].mean():.0f}, it3 {1000 * path[:, 3].mean():.0f},"
              f" it20 {1000 * path[:, -1].mean():.0f}")
    for a in (ax, px):
        for p in sorted(prunes):
            a.axvline(p, color="#D0D0D0", lw=0.5, zorder=0)
        a.set_xlim(0, ITER)
        a.set_xticks(range(0, ITER + 1, 5))
        a.set_xlabel("Iteration")
        S.tidy(a)
    ax.set_ylabel("Total coverage (%)")
    ax.set_title("(a) coverage", loc="left")
    n_vp = len(json.loads((P.RESULTS / "trace" / f"{BLD}_t{T}_rth05_s{SEEDS[0]}.json").read_text())["viewpoints"])
    ax.text(0.97, 0.05, f"{BLD.capitalize()}, {T}% target\n({n_vp} viewpoints, seeds {'/'.join(map(str, SEEDS))})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#333333")
    px.set_ylabel("Path length of the current set (km)")
    px.set_title("(b) path", loc="left")

    trimmed = read_csv(P.ANALYSIS / "trimmed_ladders.csv")
    lo, hi = 88.5, 94.5
    for k in ("ms", "pa05"):
        if k == "pa05":
            rows = [(x["coverage_pct"], x["trimmed_path_m"]) for x in
                    sorted((x for x in trimmed if x["building"] == BLD and x["baseline"] == k), key=lambda x: x["budget"])]
        else:
            rows = [(x["coverage_pct"], x["path_length_m"]) for x in A.ladder(BLD, k)]
        rows = np.array([r for r in rows if lo <= r[0] <= hi])
        st = dict(STYLE[k], markersize=0)
        bx.plot(rows[:, 0], rows[:, 1] / 1000, label=BASE[k] + (" (trimmed)" if k == "pa05" else ""), **st)
    bx.set_xlim(lo, hi)
    bx.set_ylim(4.1, 5.2)
    bx.set_xlabel("Total coverage (%)")
    bx.set_ylabel("Path length (km)")
    bx.set_title("(c) returned set vs greedy", loc="left")
    S.tidy(bx)

    h, l = ax.get_legend_handles_labels()
    hb, lb = bx.get_legend_handles_labels()
    fig.legend(handles=h + hb, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.2, handlelength=2.2, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.2)
    print("figure", S.save(fig, OUT, "F_convergence_mushroom_t98", final=True))


if __name__ == "__main__":
    main()
