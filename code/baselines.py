"""Greedy baselines on exactly the same model as the_method.py.

The greedy baselines of the manuscript (Section 5.2), all one routine. Shells
are standoff multiples of d0 = 6 m (run_experiments.BASELINES):

  single-shell greedy   shells = (1.0607,)                  theta = 0
  five-shell greedy     shells = 1.0607 x (0.8 ... 1.2)     theta = 0
  path-aware greedy     shells = 1.0607 x (0.8 ... 1.2)     theta = 0.5 or 1.0  (Eq. 18)

Candidates are surface points offset along their normals by shell x d0, kept
under the method's clearance rule (the_method.offset_candidates: >= C from the
ground and the building, own surface point in line of sight). Greedy repeatedly
picks the candidate with the largest marginal gain -- the number of surface points it sees that are not yet
covered -- or, for path-aware greedy, the largest
    gain / (2 * d_nn + 1) ** theta,
where d_nn is the distance to the nearest already-selected viewpoint (the first
pick is pure gain). Greedy is a prefix construction, so one run yields the whole
"ladder": the selection after b picks, for every budget b. It stops when no
candidate adds a new point; that last selection is written as an extra rung
flagged "exhausted" (the ground set's coverage ceiling).

Every rung is scored with the method's own functions -- surface sample and
normals (load_surface), exact visibility (Building.visible) and the reported open
path (final_tour) -- so the method and the baselines are compared on one model.

Trimming. Each rung is also reported TRIMMED: repeatedly remove the viewpoint
with the fewest uniquely seen points (recounted after each removal; ties ->
earliest pick) while coverage does not drop. At a rung's own coverage this
removes exactly the viewpoints later picks made redundant. `trim()` takes any
coverage floor, so a rung can also be trimmed down to another method's coverage
from the saved picks file (`--picks`: every pick's position and visible set).
`trim()` fills the ladders' `trimmed_*` fields only. The comparison tables use
`trim_redundant()`, on path-aware greedy only.

    python baselines.py --mesh ../meshes/easy_building_clean.ply --surface-points 24110 \
        --shells 1.0607 --theta 0 --budgets 150:400:5 --workers 8 --output ladder.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

import the_method as M


def parse_budgets(text):
    """'150:400:5' -> range, or '185,227,289' -> list."""
    if ":" in text:
        lo, hi, step = (int(x) for x in text.split(":"))
        return list(range(lo, hi + 1, step))
    return [int(x) for x in text.split(",")]


# =============================================================================
# Trimming
# =============================================================================
def trim(set_ptr, set_idx, n_points, floor):
    """Alive mask over the selection described by (set_ptr, set_idx).

    Repeatedly remove the viewpoint with the fewest uniquely seen points
    (recounted after each removal; ties -> lowest index, i.e. earliest pick)
    while the number of covered points stays >= floor.
    """
    n = len(set_ptr) - 1
    cam = np.repeat(np.arange(n), np.diff(set_ptr))
    pt = np.asarray(set_idx, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    while True:
        live = alive[cam]
        times_seen = np.bincount(pt[live], minlength=n_points)
        unique = np.bincount(cam[live & (times_seen[pt] == 1)], minlength=n)
        covered = int(np.count_nonzero(times_seen))
        u = np.where(alive, unique, np.iinfo(np.int64).max)
        i = int(np.argmin(u))
        if not alive[i] or covered - u[i] < floor:
            return alive
        alive[i] = False


def trim_redundant(positions, set_ptr, set_idx, n_points):
    """Alive mask after removing only fully redundant viewpoints (coverage unchanged).

    The path-aware construction score gain / (2 d + 1) ** theta run backwards, with
    unique points as the gain and d the distance to the nearest remaining viewpoint.
    A removable viewpoint has zero unique points, so every score is 0 and the order
    falls to the path cost: costliest (largest d) first, ties -> earliest pick. Unique
    counts and d are recomputed after each removal; stop when none is left.
    """
    n = len(set_ptr) - 1
    cam = np.repeat(np.arange(n), np.diff(set_ptr))
    pt = np.asarray(set_idx, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    while True:
        live = alive[cam]
        times_seen = np.bincount(pt[live], minlength=n_points)
        unique = np.bincount(cam[live & (times_seen[pt] == 1)], minlength=n)
        redundant = np.flatnonzero(alive & (unique == 0))
        if len(redundant) == 0:
            return alive
        distance, _ = KDTree(positions[alive]).query(positions[redundant], k=2)
        alive[redundant[np.lexsort((redundant, -distance[:, 1]))[0]]] = False


def floor_for(coverage_pct, n_points):
    """Covered-point count corresponding to a coverage percentage."""
    return int(math.ceil(coverage_pct / 100.0 * n_points - 1e-9))


def load_picks(path):
    blob = np.load(path)
    return {k: blob[k] for k in blob.files}


def prefix(picks, b):
    """(positions, set_ptr, set_idx) of the first b picks."""
    ptr = picks["set_ptr"][:b + 1]
    return picks["positions"][:b], ptr, picks["set_idx"][:ptr[-1]]


# =============================================================================
# Ground set and greedy construction
# =============================================================================
class GroundSet:
    """Candidates of one shell configuration with their exact visible sets."""

    def __init__(self, building, points, normals, shells, params, visible_all):
        blocks = [M.offset_candidates(building, points, normals, m, params) for m in shells]
        self.shells = tuple(shells)
        self.candidates = np.vstack([c for c, _ in blocks])
        self.sources = np.concatenate([s for _, s in blocks])      # surface point of each candidate
        self.n_points = len(points)
        sets = visible_all(self.candidates)
        sizes = np.array([s.size for s in sets], dtype=np.int64)
        # visible set of candidate i = point_index[ptr[i]:ptr[i+1]]
        self.ptr = np.concatenate([[0], np.cumsum(sizes)])
        self.point_index = np.concatenate([s.astype(np.int32) for s in sets if s.size])
        self.owner = np.repeat(np.arange(len(sets), dtype=np.int32), sizes)
        # transpose: candidates that see point p = seen_by[seen_ptr[p]:seen_ptr[p+1]]
        by_point = np.argsort(self.point_index, kind="stable")
        self.seen_by = self.owner[by_point]
        self.seen_ptr = np.concatenate([[0], np.cumsum(np.bincount(self.point_index, minlength=self.n_points))])

    def visible_set(self, i):
        return self.point_index[self.ptr[i]:self.ptr[i + 1]]


def greedy_order(ground: GroundSet, theta, max_picks, observable, log=print):
    """Greedy pick order until max_picks or no candidate adds a point.

    Gains are kept incrementally (each newly covered point decrements every
    candidate that sees it), which gives exactly the integers a full recount
    would, so the picks are those of the plain recount.
    """
    nc = len(ground.candidates)
    gains = np.bincount(ground.owner, minlength=nc).astype(np.int64)
    covered = np.zeros(ground.n_points, dtype=bool)
    available = np.ones(nc, dtype=bool)
    chosen, n_cov, n_obs, pick_gain, pick_dnn = [], [], [], [], []
    count, count_obs, t0 = 0, 0, time.time()
    while len(chosen) < max_picks:
        g = gains.copy()
        g[~available] = 0
        d_nn = np.nan
        if theta > 0.0 and chosen:
            distance = KDTree(ground.candidates[np.array(chosen)]).query(ground.candidates)[0]
            score = g / np.power(2.0 * distance + 1.0, theta)
            score[g <= 0] = -1.0
            best = int(np.argmax(score))
            d_nn = float(distance[best])
        else:
            best = int(np.argmax(g))
        if g[best] <= 0:
            break                                  # nothing left to cover from this ground set
        seen = ground.visible_set(best)
        new = seen[~covered[seen]]
        covered[new] = True
        if new.size:
            starts, ends = ground.seen_ptr[new], ground.seen_ptr[new + 1]
            hit = np.concatenate([ground.seen_by[s:e] for s, e in zip(starts, ends)])
            gains -= np.bincount(hit, minlength=nc)
        available[best] = False
        chosen.append(best)
        count += int(new.size)
        count_obs += int(np.count_nonzero(observable[new]))
        n_cov.append(count)
        n_obs.append(count_obs)
        pick_gain.append(int(g[best]))
        pick_dnn.append(d_nn)
        if len(chosen) % 250 == 0:
            log(f"    pick {len(chosen)}: coverage {100.0 * count / ground.n_points:.2f}%  ({time.time()-t0:.0f}s)")
    return (np.array(chosen, dtype=np.int64), np.array(n_cov), np.array(n_obs),
            np.array(pick_gain), np.array(pick_dnn))


# =============================================================================
# Rung scoring (worker processes)
# =============================================================================
_SCORER = {}


def _init_scorer(positions, set_ptr, set_idx, n_points, params_dict):
    _SCORER.update(positions=positions, set_ptr=set_ptr, set_idx=set_idx, n_points=n_points,
                   params=M.MethodParameters(**params_dict))


def _score_rung(b):
    s = _SCORER
    positions, ptr = s["positions"][:b], s["set_ptr"][:b + 1]
    idx = s["set_idx"][:ptr[-1]]
    _, length = M.final_tour(positions, s["params"])
    covered = int(np.count_nonzero(np.bincount(idx, minlength=s["n_points"])))
    alive = trim(ptr, idx, s["n_points"], covered)
    if alive.all():
        trimmed_length = length
    else:
        _, trimmed_length = M.final_tour(positions[alive], s["params"])
    return b, length, int(alive.sum()), trimmed_length


def build_ladders(mesh_path, surface_points, configs, budgets, params: M.MethodParameters,
                  out_dir=None, tag=None, log=print):
    """Ladders for several (name, shells, theta) configurations of one building.

    Configurations with the same shells share one visibility computation. With
    out_dir, writes {tag}__{name}.jsonl (rungs), {tag}__{name}_picks.npz and
    {tag}__{name}_manifest.json. Returns {name: rows}.
    """
    t_start = time.time()
    mesh, points, normals = M.load_surface(Path(mesh_path), surface_points, params.normal_source)
    building = M.Building(mesh, points, normals, params)
    pool = None
    if params.worker_processes > 1:
        pool = ProcessPoolExecutor(params.worker_processes, initializer=M._init_worker,
                                   initargs=(str(mesh_path), surface_points, asdict(params)))

    def visible_all(positions):
        if pool:
            chunks = np.array_split(np.arange(len(positions)), params.worker_processes * 4)
            parts = pool.map(M._visible_in_worker, [[positions[i] for i in ch] for ch in chunks])
            return [r for part in parts for r in part]
        return [building.visible(c) for c in positions]

    # observable surface: points visible from the method's own viewpoint space
    observable = np.zeros(len(points), dtype=bool)
    for s in visible_all(M.build_viewpoint_space(building, points, normals, params)):
        observable[s] = True
    n_observable = max(1, int(observable.sum()))
    log(f"observable surface: {100.0 * observable.mean():.2f}% of {len(points)} points")

    grounds, results = {}, {}
    for name, shells, theta in configs:
        shells = tuple(shells)
        if shells not in grounds:
            t0 = time.time()
            grounds = {shells: GroundSet(building, points, normals, shells, params, visible_all)}   # keep one in memory
            log(f"ground set {shells}: {len(grounds[shells].candidates)} candidates, visibility in {time.time()-t0:.0f}s")
        ground = grounds[shells]
        t0 = time.time()
        chosen, n_cov, n_obs, pick_gain, pick_dnn = greedy_order(ground, theta, max(budgets), observable, log)
        exhausted = len(chosen) < max(budgets)
        log(f"  {name}: {len(chosen)} picks in {time.time()-t0:.0f}s"
            f"{' (exhausted)' if exhausted else ''}, coverage {100.0 * n_cov[-1] / len(points):.3f}%")
        positions = ground.candidates[chosen]
        set_ptr = np.concatenate([[0], np.cumsum(ground.ptr[chosen + 1] - ground.ptr[chosen])])
        set_idx = (np.concatenate([ground.visible_set(i) for i in chosen]).astype(np.int32)
                   if len(chosen) else np.empty(0, np.int32))
        rungs = [b for b in sorted(set(budgets)) if b <= len(chosen)]
        if exhausted and len(chosen) not in rungs:
            rungs.append(len(chosen))

        t0 = time.time()
        if params.worker_processes > 1:
            with ProcessPoolExecutor(params.worker_processes, initializer=_init_scorer,
                                     initargs=(positions, set_ptr, set_idx, len(points), asdict(params))) as scorer:
                scored = list(scorer.map(_score_rung, sorted(rungs, reverse=True)))   # big tours first
        else:
            _init_scorer(positions, set_ptr, set_idx, len(points), asdict(params))
            scored = [_score_rung(b) for b in rungs]
        scored = {b: rest for b, *rest in scored}
        rows = []
        for b in sorted(rungs):
            length, trimmed_n, trimmed_length = scored[b]
            rows.append({"baseline": name, "shells": list(shells), "theta": theta, "budget": b,
                         "coverage_pct": 100.0 * n_cov[b - 1] / len(points),
                         "coverage_pct_observable": 100.0 * n_obs[b - 1] / n_observable,
                         "path_length_m": length,
                         "trimmed_viewpoints": trimmed_n, "trimmed_path_length_m": trimmed_length,
                         "exhausted": bool(exhausted and b == len(chosen)),
                         "model": "refined"})
        log(f"  {name}: {len(rows)} rungs scored in {time.time()-t0:.0f}s")
        results[name] = rows

        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{tag}__{name}"
            with open(out_dir / f"{stem}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            np.savez_compressed(out_dir / f"{stem}_picks.npz", positions=positions, set_ptr=set_ptr,
                                set_idx=set_idx, pick_gain=pick_gain, pick_dnn=pick_dnn,
                                observable=observable, n_points=np.int64(len(points)))
            (out_dir / f"{stem}_manifest.json").write_text(json.dumps({
                "building": tag, "baseline": name, "mesh": Path(mesh_path).name, "surface_points": surface_points,
                "shells": list(shells), "theta": theta, "budget_grid": [min(budgets), max(budgets)],
                "picks": len(chosen), "exhausted": bool(exhausted),
                "ceiling_coverage_pct": 100.0 * n_cov[-1] / len(points),
                "observable_pct_of_surface": 100.0 * observable.mean(),
                "ground_set_size": len(ground.candidates), "parameters": asdict(params),
                "offset_normal_source": params.normal_source,
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s_building_so_far": time.time() - t_start,
            }, indent=1))
    if pool:
        pool.shutdown()
    return results


def greedy_ladder(mesh_path, surface_points, shells, theta, budgets, params: M.MethodParameters, log=print):
    """One configuration's rungs (kept for the original command line)."""
    return build_ladders(mesh_path, surface_points, [("ladder", shells, theta)], budgets, params, log=log)["ladder"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Greedy baselines on the_method.py's model")
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--surface-points", type=int, required=True)
    parser.add_argument("--shells", default="0.8,1.0,1.2", help="standoff multipliers of d0")
    parser.add_argument("--theta", type=float, default=0.0, help="0 = plain greedy; 0.5 / 1.0 = path-aware")
    parser.add_argument("--budgets", required=True, help="'lo:hi:step' or 'b1,b2,...'")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None, help="append rows as JSON lines")
    args = parser.parse_args(argv)
    params = M.MethodParameters(worker_processes=args.workers)
    shells = tuple(float(s) for s in args.shells.split(","))
    rows = greedy_ladder(args.mesh, args.surface_points, shells, args.theta,
                         parse_budgets(args.budgets), params)
    if args.output:
        with open(args.output, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return rows


if __name__ == "__main__":
    main()
