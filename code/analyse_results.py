"""Compare every stored run with the greedy baselines at matched coverage.

    python analyse_results.py final            # final_runs.csv, final_master.csv, final_stopcost.csv
    python analyse_results.py trimmed_ladders  # trimmed_ladders.csv (Figure 5)
    python analyse_results.py ablations        # ablation_runs.csv, ablation_summary.csv (Tables 3-5, S3)

Reads results/ and writes the CSVs to rebuilt/analysis/ (paths.py); the summary tables are printed.

Matched coverage (manuscript Section 5.2): for each run, the comparator is the FIRST rung of a
baseline's ladder whose TOTAL coverage is at or above the run's (no interpolation). Single-shell
and five-shell greedy are compared as constructed. Path-aware greedy is also compared trimmed:
its matched rung after removing only fully redundant viewpoints, costliest first
(baselines.trim_redundant); coverage does not change.
Path advantage = our path / comparator path - 1, in % (negative = ours shorter).
"""
from __future__ import annotations

import csv
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import baselines as B
import paths as P
import the_method as M

LADDERS = ("ss", "ms", "pa05", "pa10")
TRIMMED = ("pa05", "pa10")
LABEL = {"ss": "single-shell", "ms": "five-shell", "pa05": "path-aware 0.5", "pa10": "path-aware 1.0"}
_PICKS = {}


def write_csv(name, rows):
    P.ANALYSIS.mkdir(parents=True, exist_ok=True)
    with open(P.ANALYSIS / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ladder(bld, name, folder="baselines"):
    return [json.loads(l) for l in open(P.RESULTS / folder / f"{bld}__{name}.jsonl")]


def matched(rows, coverage):
    return next((r for r in rows if r["coverage_pct"] >= coverage), None)


def _picks(bld, name, folder="baselines"):
    key = (bld, name, folder)
    if key not in _PICKS:
        _PICKS[key] = B.load_picks(P.RESULTS / folder / f"{bld}__{name}_picks.npz")
    return _PICKS[key]


def _trimmed(args):
    """(bld, name, budget, folder) -> (viewpoints kept, path) after trim_redundant."""
    bld, name, b, folder = args
    picks = _picks(bld, name, folder)
    positions, ptr, idx = B.prefix(picks, b)
    alive = B.trim_redundant(positions, ptr, idx, int(picks["n_points"]))
    _, length = M.final_tour(positions[alive], M.MethodParameters())
    return int(alive.sum()), length


def trimmed_rungs(keys, workers=8):
    """{(bld, name, budget, folder): (viewpoints kept, path)}; the trim depends on the rung alone."""
    keys = sorted(set(keys))
    with ProcessPoolExecutor(workers) as ex:
        return dict(zip(keys, ex.map(_trimmed, keys, chunksize=1)))


def fmt(x, spec="+.2f"):
    return "—" if x is None else format(x, spec)


# =============================================================================
RUN_NAME = re.compile(r"^(?P<bld>.+?)_t(?P<t>\d+)_(?P<arm>.+)_s(?P<seed>\d+)$")


def run_rows(folder, workers=8, ladders="baselines"):
    """One row per run in results/<folder>/: the run and its matched rung on every ladder."""
    runs = []
    for f in sorted((P.RESULTS / folder).glob("*.json")):
        r = json.loads(f.read_text())
        name = RUN_NAME.match(f.stem)
        bld, t, arm, seed = name["bld"], name["t"], name["arm"], name["seed"]
        runs.append({"building": bld, "target": t, "arm": arm, "seed": int(seed),
                     "viewpoints": r["parameters"]["number_of_viewpoints"], "coverage_pct": r["coverage_pct"],
                     "path_m": r["path_length_m"], "iterations_run": r["iterations_run"],
                     "best_iteration": r["best_iteration"], "runtime_s": r["runtime_s"]})
    lads = {(b, n): ladder(b, n, ladders) for b in {r["building"] for r in runs} for n in LADDERS}
    slots = []
    for r in runs:
        for n in LADDERS:
            m = matched(lads[(r["building"], n)], r["coverage_pct"])
            r[f"{n}_rung"] = None if m is None else m["budget"]
            r[f"{n}_adv"] = None if m is None else 100 * (r["path_m"] / m["path_length_m"] - 1)
            if m is not None and n in TRIMMED:
                slots.append((r, n, (r["building"], n, m["budget"], ladders)))
    done = trimmed_rungs((key for _, _, key in slots), workers)
    for r, n, key in slots:
        kept, length = done[key]
        r[f"{n}_trim_n"] = kept
        r[f"{n}_trim_adv"] = 100 * (r["path_m"] / length - 1)
    for r in runs:
        for n in LADDERS:
            r.setdefault(f"{n}_trim_n", None)
            r.setdefault(f"{n}_trim_adv", None)
    return runs


# =============================================================================
STOP_COSTS = (0, 2, 4, 6, 8, 10, 12, 15, 20)     # metres of path per viewpoint; at 2 m/s, c/2 seconds per stop


def mean_sd(values):
    v = [x for x in values if x is not None]
    if not v:
        return None, None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def ms_fmt(values, spec="+.2f"):
    m, s = mean_sd(values)
    return "—" if m is None else f"{format(m, spec)} ± {s:.2f}"


def table_final():
    runs = run_rows("final")
    write_csv("final_runs.csv", runs)
    cells = {}
    for r in runs:
        cells.setdefault((r["arm"], r["building"], r["target"]), []).append(r)
    order = list(dict.fromkeys(json.loads((P.RESULTS / "budgets.json").read_text())["budgets"]))
    master = []
    for arm in ("rth0", "rth05"):
        print(f"\n=== MASTER TABLE, re-insertion {'pure gain (theta_r=0)' if arm == 'rth0' else 'path-aware (theta_r=0.5)'}: "
              "path advantage vs the first rung at or above our total coverage, mean ± sd over seeds 42/43/44 "
              "(− = ours shorter); 'trim' = path-aware rung without its fully redundant viewpoints")
        print(f"{'cell':<20} {'n':>1} {'coverage':>13} | " + " | ".join(f"{LABEL[b]:>17} {'trim':>15}" for b in LADDERS))
        for bld in order:
            for t in ("90", "95", "98", "99"):
                rs = cells.get((arm, bld, t), [])
                if not rs:
                    continue
                row = {"arm": arm, "building": bld, "target": t, "viewpoints": rs[0]["viewpoints"], "seeds": len(rs)}
                row["coverage_mean"], row["coverage_sd"] = mean_sd([r["coverage_pct"] for r in rs])
                row["path_mean"], row["path_sd"] = mean_sd([r["path_m"] for r in rs])
                parts = []
                for b in LADDERS:
                    for k in ("adv", "trim_adv", "rung", "trim_n"):
                        row[f"{b}_{k}_mean"], row[f"{b}_{k}_sd"] = mean_sd([r[f"{b}_{k}"] for r in rs])
                    reached = sum(r[f"{b}_rung"] is not None for r in rs)
                    tag = "" if reached == len(rs) else f" ({reached}/{len(rs)} reach)"
                    parts.append(f"{ms_fmt([r[f'{b}_adv'] for r in rs]):>17} {ms_fmt([r[f'{b}_trim_adv'] for r in rs]):>15}{tag}")
                master.append(row)
                print(f"{bld + '@' + str(rs[0]['viewpoints']) + ' t' + t:<20} {len(rs)} "
                      f"{ms_fmt([r['coverage_pct'] for r in rs], '.2f'):>13} | " + " | ".join(parts))
    write_csv("final_master.csv", master)

    print("\n=== VIEWPOINTS: comparator rung − ours, and after trimming path-aware greedy (mean over seeds)")
    print(f"{'cell':<20} {'arm':<6} " + " | ".join(f"{LABEL[b]:>22}" for b in LADDERS))
    for row in master:
        n = row["viewpoints"]
        cells_txt = []
        for b in LADDERS:
            if row[f"{b}_rung_mean"] is None:
                cells_txt.append(f"{'never reaches':>22}")
            elif b in TRIMMED:
                cells_txt.append(f"{row[f'{b}_rung_mean'] - n:+8.1f} / trim {row[f'{b}_trim_n_mean'] - n:+7.1f}")
            else:
                cells_txt.append(f"{row[f'{b}_rung_mean'] - n:+22.1f}")
        print(f"{row['building'] + '@' + str(n) + ' t' + row['target']:<20} {row['arm']:<6} " + " | ".join(cells_txt))

    print("\n=== WIN RATE vs per-viewpoint stop cost c: J = path + c * viewpoints, cell means; % of cells where ours is lower")
    print("c (m/viewpoint): " + " ".join(f"{c:>5}" for c in STOP_COSTS))
    stop = []
    for arm in ("rth0", "rth05"):
        rows = [m for m in master if m["arm"] == arm]
        for b in LADDERS:
            for trimmed in (False, True) if b in TRIMMED else (False,):
                wins = []
                for c in STOP_COSTS:
                    won = total = 0
                    for m in rows:
                        if m[f"{b}_rung_mean"] is None:
                            won += 1                           # greedy never reaches our coverage
                            total += 1
                            continue
                        ours = m["path_mean"] + c * m["viewpoints"]
                        gp = m["path_mean"] / (1 + m[f"{b}_{'trim_adv' if trimmed else 'adv'}_mean"] / 100)
                        gn = m[f"{b}_{'trim_n' if trimmed else 'rung'}_mean"]
                        won += ours < gp + c * gn
                        total += 1
                    wins.append(100.0 * won / total)
                label = f"{arm} vs {LABEL[b]}{' trimmed' if trimmed else ''}"
                stop.append({"comparison": label, **{f"c{c}": w for c, w in zip(STOP_COSTS, wins)}})
                print(f"{label:<38} " + " ".join(f"{w:5.0f}" for w in wins))
    write_csv("final_stopcost.csv", stop)

    print("\n=== RUNTIME (s, median over seeds; two runs shared the machine, 6 worker processes each, below-normal priority)")
    print(f"{'building':<11} " + " ".join(f"{a}/t{t:>2}" .rjust(10) for a in ("rth0", "rth05") for t in ("90", "95", "98", "99")))
    for bld in order:
        vals = []
        for a in ("rth0", "rth05"):
            for t in ("90", "95", "98", "99"):
                rs = cells.get((a, bld, t), [])
                vals.append(f"{np.median([r['runtime_s'] for r in rs]):10.0f}" if rs else f"{'—':>10}")
        print(f"{bld:<11} " + " ".join(vals))


# =============================================================================
ABLATION_LABEL = {
    "method": "the method (both operators)", "a1_init_only": "A1 random start only",
    "a1_prune_only": "A1 prune & reinsert only", "a1_refine_only": "A1 refinement only (= A2 free axes)",
    "a2_tangential": "A2 tangential axes only", "a2_normal": "A2 normal axis only",
    "a4_constructed": "A4 candidate-free re-insertion", "a6_scale0.75": "A6 proposal scale 0.75",
    "a6_scale3.0": "A6 proposal scale 3.0", "a6_smin0.0001": "A6 sigma_min 0.0001 m",
    "a6_smin0.05": "A6 sigma_min 0.05 m", "a6_smax0.3": "A6 sigma_max 0.3 m", "a6_smax1.2": "A6 sigma_max 1.2 m",
    "method_rth05": "the method, theta_r = 0.5", "a1_prune_only_rth05": "A1 prune & reinsert only, theta_r = 0.5",
    "a4_constructed_rth05": "A4 candidate-free re-insertion, theta_r = 0.5",
    "a6_scale0.75_rth05": "A6 scale 0.75, theta_r = 0.5", "a6_scale3.0_rth05": "A6 scale 3.0, theta_r = 0.5",
    "a6_smin0.0001_rth05": "A6 sigma_min 0.0001, theta_r = 0.5", "a6_smin0.05_rth05": "A6 sigma_min 0.05, theta_r = 0.5",
    "a6_smax0.3_rth05": "A6 sigma_max 0.3, theta_r = 0.5", "a6_smax1.2_rth05": "A6 sigma_max 1.2, theta_r = 0.5"}


def table_trimmed_ladders():
    """Every path-aware rung without its fully redundant viewpoints, for the path-vs-coverage
    figure (Figure 5); the tables trim only the matched rungs."""
    import run_experiments as Q
    keys =[(bld, n, r["budget"], "baselines") for bld in Q.BUILDINGS for n in TRIMMED for r in ladder(bld, n)]
    done = trimmed_rungs(keys)
    rows = []
    for bld, n, b, folder in keys:
        r = next(x for x in ladder(bld, n) if x["budget"] == b)
        kept, length = done[(bld, n, b, folder)]
        rows.append({"building": bld, "baseline": n, "budget": b, "coverage_pct": r["coverage_pct"],
                     "trimmed_viewpoints": kept, "trimmed_path_m": length})
    write_csv("trimmed_ladders.csv", rows)
    print(f"trimmed_ladders.csv: {len(rows)} rungs")


def table_ablations():
    runs = run_rows("ablations")
    keep = {(a["building"], a["target"]) for a in runs}
    ref = [dict(r, arm="method" if r["arm"] == "rth0" else "method_rth05") for r in run_rows("final")
           if r["arm"] in ("rth0", "rth05") and (r["building"], r["target"]) in keep]
    allr = ref + runs
    write_csv("ablation_runs.csv", allr)
    cells = sorted({(r["building"], r["target"]) for r in runs}, key=lambda c: (c[0], int(c[1])))
    base = {(r["arm"], r["building"], r["target"], r["seed"]): r for r in ref}
    out = []
    print("ABLATIONS (seeds 42/43/44, mean ± sd). Δcov = arm − the method, same seed. Path advantage at matched coverage, − = shorter.")
    for bld, t in cells:
        print(f"\n--- {bld} t{t}")
        print(f"{'arm':<38} {'coverage':>14} {'Δcov':>7} {'path m':>8} | {'vs 5-shell':>15} {'vs PA0.5 trim':>15}")
        for arm in ABLATION_LABEL:
            rs = [r for r in allr if r["arm"] == arm and r["building"] == bld and r["target"] == t]
            if not rs:
                continue
            ref_arm = "method_rth05" if arm.endswith("_rth05") else "method"
            d = [r["coverage_pct"] - base[(ref_arm, bld, t, r["seed"])]["coverage_pct"] for r in rs
                 if (ref_arm, bld, t, r["seed"]) in base]
            row = {"arm": arm, "building": bld, "target": t, "seeds": len(rs)}
            row["coverage_mean"], row["coverage_sd"] = mean_sd([r["coverage_pct"] for r in rs])
            row["d_coverage"] = float(np.mean(d)) if d else None
            row["path_mean"], _ = mean_sd([r["path_m"] for r in rs])
            row["adv_ms_mean"], _ = mean_sd([r["ms_adv"] for r in rs])
            row["adv_pa05_trim_mean"], _ = mean_sd([r["pa05_trim_adv"] for r in rs])
            out.append(row)
            print(f"{ABLATION_LABEL[arm]:<38} {ms_fmt([r['coverage_pct'] for r in rs], '.2f'):>14} "
                  f"{fmt(row['d_coverage']):>7} {row['path_mean']:8.0f} | {ms_fmt([r['ms_adv'] for r in rs]):>15} "
                  f"{ms_fmt([r['pa05_trim_adv'] for r in rs]):>15}")
    write_csv("ablation_summary.csv", out)


if __name__ == "__main__":
    for what in sys.argv[1:] or ["final", "trimmed_ladders", "ablations"]:
        {"final": table_final, "trimmed_ladders": table_trimmed_ladders, "ablations": table_ablations}[what]()
        print()
