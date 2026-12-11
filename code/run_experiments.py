"""Re-run the paper's experiments (needs the meshes: meshes/README.md).

    python run_experiments.py baselines budgets final     # greedy ladders, budgets, the 144 main runs
    python run_experiments.py ablations ablations_rth05   # Tables 3-5 and S3
    python run_experiments.py trace moves                 # Figures 4 and 7 (trace), Table 4 (moves)

Writes to rebuilt/runs/ (same layout as results/); a run whose output file exists is skipped, so the
queue can be stopped and resumed. To analyse your own runs, point analyse_results.py at them:
RESULTS_DIR=rebuilt/runs python analyse_results.py.

  baselines/{bld}__{ss|ms|pa05|pa10}.jsonl     greedy ladders: one row per budget (rung)
  baselines/{bld}__*_picks.npz                 every pick's position and visible set
  baselines/{bld}__*_manifest.json             provenance
  budgets.json                                 viewpoint budget M per building and target
  final/{bld}_t{T}_{arm}_s{seed}.json          the method, both re-insertion rules, seeds 42/43/44
  ablations/, trace/, moves/                   the ablation arms and the recorded re-runs

Exactness: a run on the same mesh AND the same surface sample (meshes/cache/*.npz) reproduces the
stored result exactly. Rebuilt meshes give a different surface sample, so the numbers differ
slightly (meshes/README.md).

Seeds. Seeds 101 and 102 on the two tuning buildings (twin, concave) were used to tune the
method before the main runs (not part of this release); seeds 42/43/44 and all six buildings are
the reported test runs.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import paths as P

SRC = P.ROOT / "code"
OUT = P.REBUILT / "runs"
PY = sys.executable
DATA = P.MESHES
PROGRESS = OUT / "queue_progress.txt"

BUILDINGS = {  # mesh, surface points (cleaned area x 1.31); tuning buildings first
    "twin":       ("twin_towers_clean.ply",         54425),
    "concave":    ("concave_building_clean.ply",    57627),
    "easy":       ("easy_building_clean.ply",       24110),
    "mushroom":   ("mushroom_building_clean.ply",   69821),
    "elevator":   ("elevator_building_clean.ply",   51800),
    "inside_out": ("inside_out_building_clean.ply", 50090),
}
# Five-shell ground set: 6.36 m (the flat-wall footprint optimum, 9 m / sqrt 2) x {0.8, 0.9, 1.0, 1.1, 1.2}
# = 5.09 / 5.73 / 6.36 / 7.00 / 7.64 m, written as multiples of d0 = 6 m.
SHELLS5 = (0.8486, 0.9546, 1.0607, 1.1668, 1.2728)
BASELINES = [("ss", (1.0607,), 0.0),            # single-shell greedy
             ("ms", SHELLS5, 0.0),               # five-shell greedy
             ("pa05", SHELLS5, 0.5),             # path-aware greedy, theta = 0.5
             ("pa10", SHELLS5, 1.0)]             # path-aware greedy, theta = 1.0
BUDGET_GRID = "5:4000:5"                         # greedy stops earlier when the ground set is exhausted
TARGETS = (90, 95, 98, 99)                       # observable-coverage targets for the budget rule

# Two runs at a time, 6 worker processes each (the reported runtimes were measured this way).
SLOTS, WORKERS_PER_RUN = 2, 6

# Main runs: test seeds on all six buildings, the_method.py defaults, both re-insertion rules
# (theta_r = 0 pure gain, 0.5 path-aware).
FINAL_SEEDS = (42, 43, 44)
FINAL_TARGETS = (90, 95, 98, 99)
FINAL_ARMS = {"rth0": {"reinsertion_cost_exponent": 0.0}, "rth05": {"reinsertion_cost_exponent": 0.5}}


def note(text):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")


def phase_baselines(folder="baselines"):
    import baselines as B
    import the_method as M
    params = M.MethodParameters(worker_processes=12)
    for bld, (mesh, npts) in BUILDINGS.items():
        todo = [c for c in BASELINES if not (OUT / folder / f"{bld}__{c[0]}_manifest.json").exists()]
        if not todo:
            continue
        t0 = time.time()
        B.build_ladders(DATA / mesh, npts, todo, B.parse_budgets(BUDGET_GRID), params,
                        out_dir=OUT / folder, tag=bld, log=lambda s: print(f"[{bld}] {s}", flush=True))
        note(f"{folder} {bld}: {', '.join(c[0] for c in todo)} in {time.time()-t0:.0f}s")


def phase_budgets():
    """Budget M: the smallest rung of the five-shell ladder reaching T% of the observable surface."""
    budgets = {}
    for bld in BUILDINGS:
        rows = [json.loads(l) for l in open(OUT / "baselines" / f"{bld}__ms.jsonl")]
        cell = {}
        for t in TARGETS:
            hit = next((r for r in rows if r["coverage_pct_observable"] >= t), None)
            cell[str(t)] = None if hit is None else {"budget": hit["budget"],
                                                    "greedy_observable_pct": hit["coverage_pct_observable"],
                                                    "greedy_total_pct": hit["coverage_pct"]}
        budgets[bld] = cell
    (OUT / "budgets.json").write_text(json.dumps({
        "rule": "smallest rung of the five-shell plain greedy ladder (6.36 m x 0.8..1.2, step 5, refined model) "
                "reaching T% of the observable surface",
        "budgets": budgets}, indent=1))
    note("budgets: " + "; ".join(f"{b} " + "/".join(str(c[str(t)]["budget"]) if c[str(t)] else "-" for t in TARGETS)
                                 for b, c in budgets.items()))


def run_one(job):
    bld, t, n, seed, arm, overrides, out = job
    mesh, npts = BUILDINGS[bld]
    cmd = [PY, str(SRC / "the_method.py"), "--mesh", str(DATA / mesh), "--surface-points", str(npts),
           "--viewpoints", str(n), "--seed", str(seed), "--workers", str(WORKERS_PER_RUN),
           "--output", str(out)]
    # theta_r is always passed. Every arm below was defined when the_method.py's default was
    # theta_r = 0, so an arm that does not name it means theta_r = 0.
    for k, v in {"reinsertion_cost_exponent": 0.0, **overrides}.items():
        cmd += ["--set", f"{k}={v}"]
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=str(SRC), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    extra = ""
    if rc == 0 and out.exists():
        r = json.loads(out.read_text())
        extra = f"cov {r['coverage_pct']:6.2f}  path {r['path_length_m']:8.1f}  ran {r['iterations_run']}"
    note(f"{out.parent.name} {bld}@{n} t{t} s{seed} {arm:<36} rc={rc} {time.time()-t0:5.0f}s  {extra}")


def run_grid(folder, buildings, targets, seeds, arms):
    """Every (seed, target, building, arm) run not yet on disk, in that order (interleaved, so
    runtime is not confounded with condition)."""
    budgets = json.loads((OUT / "budgets.json").read_text())["budgets"]
    (OUT / folder).mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in seeds:
        for t in targets:
            for bld in buildings:
                for arm, overrides in arms.items():
                    out = OUT / folder / f"{bld}_t{t}_{arm}_s{seed}.json"
                    if not out.exists():
                        jobs.append((bld, t, budgets[bld][str(t)]["budget"], seed, arm, overrides, out))
    note(f"{folder}: {len(jobs)} runs queued")
    with ThreadPoolExecutor(SLOTS) as ex:
        list(ex.map(run_one, jobs))
    note(f"{folder}: done")


def phase_final():
    run_grid("final", BUILDINGS, FINAL_TARGETS, FINAL_SEEDS, FINAL_ARMS)


# Ablations, on the two complexity extremes; arm names keep their working labels: a1 components
# (Table 3), a2 proposal axes (Table 4b), a4 candidate-free re-insertion (Table 5), a6 proposal
# scale (Table S3). The reference ("the method") is the main run at
# the same cell and seed.
ABLATION_BUILDINGS = ("easy", "mushroom")
ABLATION_TARGETS = (90, 98)
ABLATION_ARMS = {
    "a1_init_only":   {"refinement": "false", "prune_fraction_rho": 0.0},
    "a1_prune_only":  {"refinement": "false"},
    "a1_refine_only": {"prune_fraction_rho": 0.0},
    "a2_tangential":  {"proposal_axes": "tangential", "prune_fraction_rho": 0.0},
    "a2_normal":      {"proposal_axes": "normal", "prune_fraction_rho": 0.0},
    "a4_constructed": {"reinsertion_source": "constructed"},
    "a6_scale0.75":   {"proposal_scale": 0.75},
    "a6_scale3.0":    {"proposal_scale": 3.0},
    "a6_smin0.0001":  {"proposal_sigma_min_m": 0.0001},
    "a6_smin0.05":    {"proposal_sigma_min_m": 0.05},
    "a6_smax0.3":     {"proposal_sigma_max_m": 0.3},
    "a6_smax1.2":     {"proposal_sigma_max_m": 1.2},
}
# The same ablations with the reported re-insertion rule (theta_r = 0.5), for the arms whose result
# depends on it (the others have prune-and-reinsert off).
ABLATION_ARMS_RTH05 = {
    f"{arm}_rth05": dict(o, reinsertion_cost_exponent=0.5)
    for arm, o in ABLATION_ARMS.items() if arm in ("a1_prune_only", "a4_constructed") or arm.startswith("a6_")}


def phase_ablations():
    # a4_constructed at theta_r = 0 is not reported (the paper uses a4_constructed_rth05 only)
    arms = {k: v for k, v in ABLATION_ARMS.items() if k != "a4_constructed"}
    run_grid("ablations", ABLATION_BUILDINGS, ABLATION_TARGETS, FINAL_SEEDS, arms)


def phase_ablations_rth05():
    run_grid("ablations", ABLATION_BUILDINGS, ABLATION_TARGETS, FINAL_SEEDS, ABLATION_ARMS_RTH05)


# Recorded re-runs. record_trace logs each iteration's path and the initial set, record_moves
# each iteration's refinement moves split into tangent plane and normal; neither draws random
# numbers, so every recorded run reproduces its main or ablation run exactly.
# Trace: Figure 4 (easy 90%) and Figure 7 (mushroom 98%: the method at theta_r = 0.5 and 0,
# refinement alone, prune-and-reinsert alone). Moves: Table 4, the method at theta_r = 0.5.
TRACE = {("easy", 90): {"rth05": FINAL_ARMS["rth05"]},
         ("mushroom", 98): {"rth05": FINAL_ARMS["rth05"],
                            "a1_refine_only": ABLATION_ARMS["a1_refine_only"],
                            "a1_prune_only_rth05": ABLATION_ARMS_RTH05["a1_prune_only_rth05"],
                            "rth0": FINAL_ARMS["rth0"]}}
TRACE_SEEDS = {("easy", 90): (42,), ("mushroom", 98): FINAL_SEEDS}


def phase_trace():
    budgets = json.loads((OUT / "budgets.json").read_text())["budgets"]
    (OUT / "trace").mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in FINAL_SEEDS:
        for (bld, t), arms in TRACE.items():
            if seed not in TRACE_SEEDS[(bld, t)]:
                continue
            for arm, overrides in arms.items():
                out = OUT / "trace" / f"{bld}_t{t}_{arm}_s{seed}.json"
                if not out.exists():
                    jobs.append((bld, t, budgets[bld][str(t)]["budget"], seed, arm,
                                 dict(overrides, record_trace="true"), out))
    note(f"trace: {len(jobs)} runs queued")
    with ThreadPoolExecutor(SLOTS) as ex:
        list(ex.map(run_one, jobs))
    note("trace: done")


def phase_moves():
    arms = {"rth05_moves": dict(FINAL_ARMS["rth05"], record_moves="true")}
    run_grid("moves", ABLATION_BUILDINGS, ABLATION_TARGETS, FINAL_SEEDS, arms)


PHASES = {"baselines": phase_baselines, "budgets": phase_budgets, "final": phase_final,
          "ablations": phase_ablations, "ablations_rth05": phase_ablations_rth05,
          "trace": phase_trace, "moves": phase_moves}

if __name__ == "__main__":
    for ph in sys.argv[1:] or list(PHASES):
        PHASES[ph]()
