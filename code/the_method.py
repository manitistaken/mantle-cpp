"""MANTLE: geometry-aware moving-viewpoint coverage path planning.

Reference implementation of the method described in the paper (preprint: https://engrxiv.org/preprint/view/6532).

Section, equation and algorithm-line numbers in this file are the paper's.

A fixed number M of camera viewpoints is placed around a building point cloud
and moved continuously. In every iteration each viewpoint draws k Gaussian
proposals shaped by the local surface geometry (Section 4.1) and keeps the one
with the best per-viewpoint score

    G(v) = |C_m(v)| - gamma * L_m(v)                                (Eq. 12)

where C_m is the marginal coverage, the points no other viewpoint sees
(Eq. 10), and L_m is the detour v adds to the current tour (Eq. 11). Every t_p
iterations the ceil(rho*M) viewpoints with the fewest uniquely seen points are
removed and as many are re-inserted one at a time from the viewpoint space, each
the candidate with the highest

    S(v) = (points v adds) / (2 d_nn(v) + 1)^theta_r                (Eq. 18)

with d_nn the distance to the nearest viewpoint in the set and theta_r = 0.5
(Section 4.3). The method returns the highest-coverage iterate and an open
visiting path that starts at the lowest viewpoint.

Usage
-----
    python the_method.py --mesh ../data/easy_building_clean.ply \
        --surface-points 24110 --viewpoints 180 --seed 42 --workers 8 \
        --output result.json

    python the_method.py ... --reinsertion-theta 0   # pure-gain re-insertion,
                                                     # the theta_r = 0 variant

Requirements: Python >= 3.10, numpy, scipy, open3d >= 0.17.

Surface, viewpoint space and clearance (Sections 3.1-3.2)
-----------------------------------------------------------
Surface points are a fixed uniform sample of the mesh (cached per building);
each takes the unit normal of the triangle it lies on ("face normals"). The
viewpoint space is every surface point offset by d0 = 6 m along that normal,
kept only when it respects the clearance C and the segment back to its own
point is unobstructed. C = 2 m applies everywhere: every candidate and every
camera position keeps at least C from the ground (z >= C) and from the building
(distance to the mesh >= C). Initialisation and re-insertion draw from the
viewpoint space; during refinement a proposal that violates the clearance is
discarded. The greedy baselines (baselines.py) use the same rule for their
candidates.

Visibility model (Section 3.2)
------------------------------
A surface point p is visible from a camera at c when
  1. distance:      |p - c| <= d_max                        (Eq. 3; exact ball query)
  2. field of view: angle(d, p - c) <= half the field of view              (Eq. 4)
  3. occlusion:     the segment c -> p does not hit the mesh earlier
  4. facing:        the point's outward face normal points toward the camera
The viewing direction d is a function of the position alone: the direction from
c to the mean of the 16 nearest points satisfying 1 and 4 (and 3 when evaluated
exactly), with its pitch clamped to +-45 degrees and its heading unchanged.
During refinement, condition 3 is skipped for speed (condition 4, back-face
culling, stands in for it); every coverage that is counted, ranked or reported
uses the exact ray cast.

Determinism and parallelism
---------------------------
All randomness comes from numpy's legacy global generator, re-seeded at every
iteration from (seed, iteration). The proposals of an iteration are drawn up
front, in viewpoint order, so viewpoints can be refined in parallel worker
processes without changing any result. Refinement is simultaneous: each
viewpoint is scored against the configuration at the start of the iteration
(Section 4.2).

"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.linalg import eigh
from scipy.spatial import KDTree


# =============================================================================
# Parameters
# =============================================================================
@dataclass(frozen=True)
class MethodParameters:
    """Every tunable of the method. Names follow the manuscript's symbols."""

    # --- problem size ----------------------------------------------------------
    number_of_viewpoints: int = 185                 # M
    iterations: int = 20                            # T
    seed: int = 42

    # --- surface and viewpoint space (Sections 3.1-3.2) ------------------------
    normal_source: str = "face"                     # "face": unit normal of the triangle each point lies on
                                                    # "interpolated": smoothed vertex normals
    nominal_viewing_distance_m: float = 6.0         # d0: candidates are surface points offset by d0 along the normal
    clearance_m: float = 2.0                        # C: every candidate and camera keeps >= C from the ground
                                                    # (z >= C) AND from the building (distance to the mesh >= C)

    # --- visibility (Section 3.2) ----------------------------------------------
    sensing_range_m: float = 9.0                    # d_max = 1.5 * d0
    field_of_view_degrees: float = 90.0             # 2 * phi
    aim_neighbour_count: int = 16
    pitch_limit_degrees: float = 45.0               # |pitch of the aim| <= 45 degrees
    occlusion_tolerance_m: float = 0.05             # a ray hit within this of the point counts as unobstructed

    # --- per-viewpoint score G (Eq. 10-12) -------------------------------------
    detour_weight_gamma: float = 2.0                # gamma: score points per metre of detour

    # --- proposal distribution (Section 4.1, Eq. 17) ---------------------------
    proposals_per_viewpoint: int = 25               # k (the incumbent is always a candidate as well)
    proposal_scale: float = 1.5                     # sigma_i = 1.5 * sqrt(eigenvalue_i)
    proposal_sigma_min_m: float = 1e-3
    proposal_sigma_max_m: float = 0.6               # sigma_max, applied on every axis

    # --- prune-and-reinsert (Section 4.3) --------------------------------------
    prune_fraction_rho: float = 0.10                # rho: ceil(rho * M) viewpoints per prune
    prune_interval: int = 3                         # t_p: prune after iterations t = 3, 6, 9, ... (never the last)
    reinsertion_cost_exponent: float = 0.5          # theta_r: re-insert by gain / (2 d_nn + 1)^theta_r (Eq. 18);
                                                    # 0 = pure gain, the supplementary variant

    # --- ablation switches (defaults = the method) ---------------------------------
    refinement: bool = True                         # False: no local refinement (ablation, Table 3)
    proposal_axes: str = "all"                      # "all" | "tangential" | "normal" (ablation, Table 4b)
    reinsertion_source: str = "viewpoint_space"     # "viewpoint_space" | "constructed" from uncovered
                                                    # clusters, no candidate set (ablation, Table 5)
    record_moves: bool = False                      # log each iteration's refinement moves split into the
                                                    # local tangent plane and normal (analysis only)
    record_trace: bool = False                      # log each iteration's path (the reported open tour of
                                                    # that iteration's set) and the initial set (figures only;
                                                    # deterministic, draws no random numbers)

    # --- iteration extension -----------------------------------------------------
    extend_while_dominating: bool = True            # after T, run blocks of t_p iterations while the best
    max_iterations: int = 40                        # set strictly dominates the previous one (cov >=, path <=)

    # --- tours -----------------------------------------------------------------
    two_opt_rounds: int = 40                        # cap on 2-opt improvement rounds

    # --- execution ---------------------------------------------------------------
    worker_processes: int = 1



def iteration_seed(seed: int, iteration: int) -> int:
    """Seed of the random stream of one refinement sweep (stable across runs)."""
    return (seed * 1_000_003 + iteration * 10_007) % (2**31 - 1)


# =============================================================================
# Surface sample and viewpoint space
# =============================================================================
def load_surface(mesh_path, surface_points: int, normal_source: str = "face", sample_seed: int = 42):
    """Mesh, a uniform surface sample and its outward unit normals.

    The sample is drawn once (seeded) and cached next to the mesh
    (`<mesh dir>/cache/<stem>_n<N>_s<seed>.npz`); every run on a building
    reloads the identical cloud.

    Normals: the sampler interpolates SMOOTHED vertex normals across each
    triangle. At a building corner a vertex normal is the average of the two
    facades meeting there (pointing diagonally), and on a large flat triangle
    that diagonal is blended over much of the face: ~20% of points end up with
    a normal more than 45 degrees off their own facade, and the blend is not
    unit length. With normal_source="face" each point instead takes the exact
    normal of the triangle it lies on.
    """
    mesh_path = Path(mesh_path)
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty():
        raise ValueError(f"{mesh_path} is empty or not a readable mesh")
    mesh.compute_vertex_normals()
    cache = mesh_path.parent / "cache" / f"{mesh_path.stem}_n{surface_points}_s{sample_seed}.npz"
    if cache.exists():
        blob = np.load(cache)
        points, normals = blob["points"], blob["normals"]
    else:
        o3d.utility.random.seed(sample_seed)
        sample = mesh.sample_points_uniformly(number_of_points=surface_points)
        points, normals = np.asarray(sample.points), np.asarray(sample.normals)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, points=points, normals=normals)
    points = np.asarray(points, dtype=np.float64)
    if normal_source == "face":
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        closest = scene.compute_closest_points(o3d.core.Tensor(points.astype(np.float32)))
        normals = closest["primitive_normals"].numpy().astype(np.float64)
    return mesh, points, np.ascontiguousarray(normals, dtype=np.float64)


def offset_candidates(building, points, offset_normals, multiplier, params: MethodParameters):
    """Surface points offset by multiplier x d0 along `offset_normals`.

    A candidate is kept when it keeps the clearance C from the ground and the
    building, and the segment back to its own surface point is unobstructed (an
    offset that runs into or through the structure is not a viewpoint of that
    point). Returns (positions, surface-point index of each).
    """
    candidates = points + params.nominal_viewing_distance_m * offset_normals * multiplier
    keep = candidates[:, 2] >= params.clearance_m
    idx = np.flatnonzero(keep)
    keep[idx] = building.clearance_ok(candidates[idx])
    idx = np.flatnonzero(keep)
    offsets = candidates[idx] - points[idx]
    length = np.linalg.norm(offsets, axis=1)
    directions = offsets / length[:, None]
    rays = np.hstack([points[idx] + 1e-3 * directions, directions]).astype(np.float32)
    hit = building.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    keep[idx] = hit >= length - 1e-3 - params.occlusion_tolerance_m
    return candidates[keep], np.flatnonzero(keep)


def build_viewpoint_space(building, points, normals, params: MethodParameters):
    """The method's candidate positions (Section 3.2): one shell at d0."""
    return offset_candidates(building, points, normals, 1.0, params)[0]


# =============================================================================
# Visibility
# =============================================================================
class Building:
    """Surface sample, spatial index, ray-casting scene and the visibility model.

      visible_during_refinement(c)  range + facing + field of view (occlusion
                                    approximated by back-face culling). Used for
                                    the proposals scored per viewpoint and for
                                    the local geometry (Eq. 13).
      visible(c)                    the full model including the exact ray cast.
                                    Used for every coverage that is counted,
                                    ranked or reported.
    """

    def __init__(self, mesh, points, normals, params: MethodParameters):
        self.params = params
        self.points = points
        self.normals = normals
        self.point_tree = KDTree(points)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        self.cos_half_fov = math.cos(math.radians(params.field_of_view_degrees / 2.0))
        self.pitch_limit = math.radians(params.pitch_limit_degrees)

    # -- line of sight ---------------------------------------------------------
    def _unobstructed(self, camera, indices):
        """Mask of `indices` whose segment from the camera is not hit earlier by the mesh."""
        offsets = self.points[indices] - camera
        distances = np.linalg.norm(offsets, axis=1)
        valid = distances > 1e-9
        mask = np.zeros(len(indices), dtype=bool)
        if valid.any():
            directions = offsets[valid] / distances[valid, None]
            origins = np.broadcast_to(np.asarray(camera, dtype=np.float32), directions.shape)
            rays = np.concatenate([origins, directions], axis=1).astype(np.float32)
            hit = self.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            mask[valid] = hit >= distances[valid] - self.params.occlusion_tolerance_m
        return mask

    # -- aim with pitch clamp ------------------------------------------------------
    def _clamp_pitch(self, aim, facing_normals):
        """|pitch| <= limit with the heading unchanged; straight up/down takes the
        heading from the surface it faces."""
        horizontal = float(np.hypot(aim[0], aim[1]))
        if abs(math.atan2(float(aim[2]), horizontal)) > self.pitch_limit:
            if horizontal < 1e-9:
                facing = -facing_normals.mean(axis=0)[:2]
                norm = float(np.hypot(*facing))
                aim[0], aim[1] = (facing / norm) if norm > 1e-9 else (1.0, 0.0)
                horizontal = 1.0
            aim[2] = math.copysign(horizontal * math.tan(self.pitch_limit), float(aim[2]))
        return aim / (np.linalg.norm(aim) + 1e-12)

    def _simple_visible(self, camera, exact, range_m=None):
        """The documented model. Returns sorted point indices."""
        camera = np.asarray(camera, dtype=np.float64)
        in_range = np.asarray(self.point_tree.query_ball_point(
            camera, self.params.sensing_range_m if range_m is None else range_m), dtype=np.int64)
        if in_range.size == 0:
            return in_range
        offsets = self.points[in_range] - camera
        facing = np.einsum("ij,ij->i", offsets, self.normals[in_range]) < 0.0
        candidates, offsets = in_range[facing], offsets[facing]
        if candidates.size and exact:
            seen = self._unobstructed(camera, candidates)
            candidates, offsets = candidates[seen], offsets[seen]
        if candidates.size == 0:
            return candidates
        distances = np.linalg.norm(offsets, axis=1)
        nearest = np.argsort(distances, kind="stable")[:self.params.aim_neighbour_count]
        aim = self._clamp_pitch(offsets[nearest].mean(axis=0), self.normals[candidates[nearest]])
        in_cone = offsets @ aim >= self.cos_half_fov * np.maximum(distances, 1e-12)
        return candidates[in_cone]

    # -- public interface ---------------------------------------------------------
    def visible_during_refinement(self, camera):
        return self._simple_visible(camera, exact=False)

    def visible(self, camera):
        return self._simple_visible(camera, exact=True)

    # -- local geometry -------------------------------------------------------------
    def proposal_covariance(self, camera):
        """Proposal covariance from the surface seen from `camera` (Section 4.1)."""
        return self.covariance_from_frame(self.proposal_frame(camera))

    def covariance_from_frame(self, frame):
        if frame is None:                     # nothing to estimate a plane from: isotropic proposal
            return np.eye(3) * self.params.proposal_sigma_max_m ** 2
        eigenvectors, sigmas = frame
        proposal = (eigenvectors * np.array([s ** 2 for s in sigmas], dtype=float)) @ eigenvectors.T
        return (proposal + proposal.T) * 0.5

    def proposal_frame(self, camera):
        """Local surface frame and proposal scales at `camera`, or None (isotropic).

        Eq. 13-17: eigen-decompose the covariance of the visible points; the
        smallest eigenvalue's eigenvector is the surface normal. sigma_i =
        1.5 * sqrt(e_i), clamped to [sigma_min, sigma_max] on every axis, so
        proposals spread along the facade and stay tight across it. Columns of
        the returned eigenvectors: two tangential axes, then the normal.
        """
        p = self.params
        neighbourhood = self.points[self._simple_visible(camera, exact=False)]
        for factor in (2.0, 4.0):             # too few points (corner, roof edge): widen the range
            if neighbourhood.shape[0] >= 3:
                break
            neighbourhood = self.points[self._simple_visible(
                camera, exact=False, range_m=factor * p.sensing_range_m)]
        if neighbourhood.shape[0] < 3:
            return None
        centred = neighbourhood - neighbourhood.mean(axis=0)
        covariance = (centred.T @ centred) / (len(neighbourhood) - 1)
        eigenvalues, eigenvectors = eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
        sigmas = [np.clip(p.proposal_scale * np.sqrt(max(e, 1e-12)),
                          p.proposal_sigma_min_m, p.proposal_sigma_max_m) for e in eigenvalues]
        if p.proposal_axes == "tangential":   # ablation (Table 4b): no motion along the surface normal
            sigmas[2] = 0.0
        elif p.proposal_axes == "normal":     # ablation (Table 4b): motion along the normal only
            sigmas[0] = sigmas[1] = 0.0
        return eigenvectors, sigmas

    def clearance_ok(self, positions):
        """Mask of positions at least C from the ground (z >= C) and from the mesh.

        Distance to the mesh is unsigned; a proposal cannot reach the inside of the
        building from a feasible position in practice: that needs a jump of more
        than 2C = 4 m, over six times sigma_max (the largest proposal scale per axis)."""
        positions = np.atleast_2d(np.asarray(positions, dtype=float))
        ok = positions[:, 2] >= self.params.clearance_m
        if ok.any():
            idx = np.flatnonzero(ok)
            distance = self.scene.compute_distance(o3d.core.Tensor(positions[idx].astype(np.float32))).numpy()
            ok[idx] = distance >= self.params.clearance_m
        return ok


# =============================================================================
# Tours
# =============================================================================
def nearest_neighbour_order(positions, start=0):
    """Greedy nearest-neighbour visiting order from `start`."""
    n = len(positions)
    if n <= 2:
        return np.arange(n)
    start = int(start) % n
    unused = np.ones(n, dtype=bool)
    order = np.empty(n, dtype=np.int64)
    order[0], unused[start], current = start, False, start
    for k in range(1, n):
        remaining = np.flatnonzero(unused)
        current = int(remaining[np.argmin(np.linalg.norm(positions[remaining] - positions[current], axis=1))])
        order[k], unused[current] = current, False
    return order


def two_opt(positions, order, rounds=40):
    """Best-improvement 2-opt on an OPEN path; both endpoints stay fixed."""
    order = np.asarray(order, dtype=np.int64).copy()
    n = len(order)
    if n < 4:
        return order
    for _ in range(rounds):
        improved = False
        for i in range(1, n - 2):
            a, b = positions[order[i - 1]], positions[order[i]]
            ks = np.arange(i + 1, n - 1)
            c, d = positions[order[ks]], positions[order[ks + 1]]
            gain = (np.linalg.norm(a - c, axis=1) + np.linalg.norm(b - d, axis=1)
                    - np.linalg.norm(a - b) - np.linalg.norm(c - d, axis=1))
            j = int(np.argmin(gain))
            if gain[j] < -1e-9:
                k = int(ks[j])
                order[i:k + 1] = order[i:k + 1][::-1]
                improved = True
        if not improved:
            break
    return order


def open_path_length(positions, order):
    return float(np.linalg.norm(np.diff(positions[order], axis=0), axis=1).sum())


def final_tour(positions, params: MethodParameters):
    """The reported open path (Algorithm 1, line 18): starts at the lowest
    viewpoint (take-off), nearest neighbour from it, then 2-opt with both
    endpoints fixed."""
    positions = np.asarray(positions, dtype=float)
    start = int(np.argmin(positions[:, 2]))
    order = two_opt(positions, nearest_neighbour_order(positions, start), params.two_opt_rounds)
    return order, open_path_length(positions, order)


def tour_neighbours(positions, order):
    """Neighbours used by the detour term L_m (Eq. 11) on the OPEN path `order`.

    Interior viewpoint v: its predecessor and successor, so
        L_m(v) = |v - prev| + |next - v| - |next - prev|.
    Endpoint v (the path's first or last viewpoint) has one real neighbour b.
    Using L_m = |v - b| would reward collapsing v onto b, so the missing side is
    filled by a VIRTUAL neighbour a: the nearest other viewpoint that is not b.
    L_m(v) = |v - a| + |v - b| - |a - b| then charges an endpoint for moving away
    from its local neighbourhood, exactly as an interior viewpoint is charged.
    """
    n = len(order)
    previous, following = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    for k, idx in enumerate(order):
        previous[idx] = order[k - 1] if k > 0 else -1
        following[idx] = order[k + 1] if k < n - 1 else -1
    if n >= 3:
        nearest = KDTree(positions).query(positions[[order[0], order[-1]]], k=3)[1]
        for idx, candidates, real in ((order[0], nearest[0], following[order[0]]),
                                      (order[-1], nearest[1], previous[order[-1]])):
            virtual = next(int(c) for c in candidates if c != idx and c != real)
            if previous[idx] < 0:
                previous[idx] = virtual
            else:
                following[idx] = virtual
    else:
        previous[previous < 0] = following[previous < 0]
        following[following < 0] = previous[following < 0]
    return previous, following


def initial_visiting_order(positions):
    """Nearest-neighbour order used to index the initial set. Its tie-breaking fixes which
    viewpoint gets which index, so changing it changes every run."""
    n = len(positions)
    if n <= 1:
        return np.arange(n)
    order, remaining = [0], set(range(1, n))
    while remaining:
        current = positions[order[-1]]
        nearest = min(remaining, key=lambda i: np.linalg.norm(positions[i] - current))
        order.append(nearest)
        remaining.remove(nearest)
    return np.array(order)


# =============================================================================
# Refinement of a block of viewpoints (Section 4.2) -- also runs in workers
# =============================================================================
_WORKER = {}


def _init_worker(mesh_path, surface_points, params_dict):
    params = MethodParameters(**params_dict)
    mesh, points, normals = load_surface(Path(mesh_path), surface_points, params.normal_source)
    _WORKER["building"] = Building(mesh, points, normals, params)


def refine_viewpoints(building, positions, own_visible, coverage_count, tour_previous,
                      tour_next, standard_normals, camera_indices):
    """Move each listed viewpoint to its best proposal under G (Eq. 12).

    coverage_count[p] = how many viewpoints of the start-of-iteration set see
    point p (exact model). Each viewpoint's own contribution is removed before
    scoring, so `novel` counts points NO OTHER viewpoint sees (Eq. 10).
    """
    p = building.params
    gamma = p.detour_weight_gamma
    moved, moves = [], []
    for j in camera_indices:
        camera = positions[j]
        frame = building.proposal_frame(camera)
        u, s, v = np.linalg.svd(building.covariance_from_frame(frame))
        offsets = np.dot(standard_normals[j], np.sqrt(s)[:, None] * v)
        candidates = np.vstack([camera.reshape(1, 3), offsets + camera])
        feasible = building.clearance_ok(candidates)   # proposals closer than C to the ground or the
        feasible[0] = True                             # building are discarded; the incumbent is feasible
        own = own_visible[j]
        previous, following = tour_previous[j], tour_next[j]
        shortcut = np.linalg.norm(previous - following)
        scores = np.empty(len(candidates))
        for c, candidate in enumerate(candidates):
            if not feasible[c]:
                scores[c] = np.inf
                continue
            seen = building.visible_during_refinement(candidate)
            if seen.size:
                others = coverage_count[seen] - np.isin(seen, own, assume_unique=True)
                novel = int(np.count_nonzero(others == 0))
                score = -float(novel)
            else:
                score = -0.0
            score += gamma * (np.linalg.norm(previous - candidate) + np.linalg.norm(candidate - following)
                              - shortcut)
            scores[c] = score                 # lower is better: score = -G
        best = np.nanmin(scores)
        tied = np.flatnonzero(scores <= best)
        if tied.size > 1:                     # exact tie: smallest displacement wins
            choice = int(tied[int(np.argmin(np.linalg.norm(candidates[tied] - camera, axis=1)))])
        else:
            choice = int(np.nanargmin(scores))
        moved.append(candidates[choice])
        if p.record_moves and frame is not None:
            axes, sigmas = frame
            along = (candidates[choice] - camera) @ axes      # components on tangent 1, tangent 2, normal
            moves.append((float(along[0] ** 2 + along[1] ** 2), float(along[2] ** 2), choice > 0,
                          float(sigmas[0] ** 2 + sigmas[1] ** 2), float(sigmas[2] ** 2),
                          min(sigmas[0], sigmas[1]) >= p.proposal_sigma_max_m, sigmas[2] >= p.proposal_sigma_max_m))
    return camera_indices, moved, moves


def _refine_in_worker(args):
    return refine_viewpoints(_WORKER["building"], *args)


def _visible_in_worker(positions):
    building = _WORKER["building"]
    return [building.visible(c) for c in positions]


# =============================================================================
# Algorithm 1
# =============================================================================
class MovingViewpointPlanner:
    """Geometry-aware moving-viewpoint local search (Algorithm 1)."""

    def __init__(self, mesh_path, surface_points, params: MethodParameters, log=print):
        self.mesh_path, self.surface_points, self.params, self.log = Path(mesh_path), surface_points, params, log
        mesh, points, normals = load_surface(self.mesh_path, surface_points, params.normal_source)
        self.building = Building(mesh, points, normals, params)
        self.candidates = build_viewpoint_space(self.building, points, normals, params)
        self.pool = None
        if params.worker_processes > 1:
            self.pool = ProcessPoolExecutor(params.worker_processes, initializer=_init_worker,
                                            initargs=(str(self.mesh_path), surface_points, asdict(params)))
        self._visible_cache = {}
        self._moves = []                           # record_moves: this iteration's refinement moves
        self._candidate_incidence = None
        self._current_iteration = 0                # seeds candidate-free re-insertion's proposals

    # -- exact visibility, computed once per distinct position ------------------
    def _compute_visible(self, positions):
        if self.pool and len(positions) > 64:
            chunks = np.array_split(np.arange(len(positions)), self.params.worker_processes * 4)
            parts = self.pool.map(_visible_in_worker, [[positions[i] for i in ch] for ch in chunks])
            return [r for part in parts for r in part]
        return [self.building.visible(c) for c in positions]

    def visible_sets(self, positions):
        keys = [np.asarray(c, dtype=np.float64).tobytes() for c in positions]
        missing = [i for i, k in enumerate(keys) if k not in self._visible_cache]
        if missing:
            for i, r in zip(missing, self._compute_visible([positions[i] for i in missing])):
                self._visible_cache[keys[i]] = r
        return [self._visible_cache[k] for k in keys]

    def candidate_incidence(self):
        """(point index, candidate index) pairs over the whole viewpoint space,
        so one bincount scores every candidate's marginal gain at once."""
        if self._candidate_incidence is None:
            t0 = time.time()
            sets = self._compute_visible(self.candidates)
            point_index = np.concatenate([s.astype(np.int32) for s in sets if s.size])
            owner = np.concatenate([np.full(s.size, i, dtype=np.int32) for i, s in enumerate(sets) if s.size])
            self._candidate_incidence = (point_index, owner)
            self.log(f"viewpoint space: {len(self.candidates)} candidates, visibility in {time.time()-t0:.1f}s")
        return self._candidate_incidence

    def coverage_count(self, positions):
        count = np.zeros(len(self.building.points), dtype=np.int16)
        for s in self.visible_sets(positions):
            if s.size:
                count[s] += 1
        return count

    # -- Algorithm 1, lines 28-33 ---------------------------------------------------
    def prune_and_reinsert(self, positions):
        """Remove the viewpoints with the fewest uniquely seen points and re-insert
        as many, one at a time, each the viewpoint-space candidate with the highest
        S (Eq. 18) on exact visibility (Section 4.3)."""
        p = self.params
        count = int(math.ceil(p.prune_fraction_rho * len(positions) - 1e-9))
        if count <= 0:
            return positions
        sets = self.visible_sets(positions)
        times_seen = np.zeros(len(self.building.points), dtype=np.int32)
        for s in sets:
            if s.size:
                times_seen[s] += 1
        unique = np.array([int(np.count_nonzero(times_seen[s] == 1)) if s.size else 0 for s in sets])
        drop = np.argsort(unique, kind="stable")[:count]
        keep = np.setdiff1d(np.arange(len(positions)), drop)
        covered = np.zeros(len(self.building.points), dtype=bool)
        for k in keep:
            if sets[k].size:
                covered[sets[k]] = True
        if p.reinsertion_source == "constructed":
            inserted = self._constructed_reinsertion(covered, count, positions[keep])
            new = list(positions[keep]) + inserted
            while len(new) < len(positions):
                new.append(positions[drop[len(new) - len(keep)]])
            return np.asarray(new, dtype=float)
        point_index, owner = self.candidate_incidence()
        available = np.ones(len(self.candidates), dtype=bool)
        inserted, placed = [], list(positions[keep])
        theta = p.reinsertion_cost_exponent
        for _ in range(count):
            gains = np.bincount(owner[~covered[point_index]], minlength=len(self.candidates))
            gains[~available] = 0
            if theta > 0 and placed:
                # path-aware re-insertion: gain per (out-and-back) distance to the
                # nearest viewpoint already in the set, the path-aware greedy rule
                distance = KDTree(np.asarray(placed)).query(self.candidates)[0]
                score = gains / np.power(2.0 * distance + 1.0, theta)
                score[gains <= 0] = -1.0
                best = int(np.argmax(score))
            else:
                best = int(np.argmax(gains))
            if gains[best] <= 0:
                break
            placed.append(self.candidates[best])
            covered[point_index[owner == best]] = True
            available[best] = False
            inserted.append(self.candidates[best])
        new = list(positions[keep]) + inserted
        while len(new) < len(positions):          # nothing left to gain: keep dropped viewpoints
            new.append(positions[drop[len(new) - len(keep)]])
        return np.asarray(new, dtype=float)

    def _constructed_reinsertion(self, covered, count, kept):
        """Candidate-free re-insertion (Section 4.3, Table 5): re-insertion WITHOUT
        the viewpoint space. Repeated until `count` viewpoints are inserted:

          1. target: the uncovered point with the most uncovered points within d0
             of it (density only); those points are the target patch;
          2. base: the target point offset by d0 along its own normal;
          3. proposals: the base plus k draws from the proposal distribution of
             Section 4.1 estimated at the base; any closer than C to a surface
             is discarded;
          4. each is scored on exact visibility by Eq. 18,
             gain / (2 d_nn + 1)^theta_r, d_nn = distance to the nearest viewpoint
             in the set (`kept` plus those inserted so far); the best is inserted;
          5. if none adds coverage, the patch is skipped without using a viewpoint.

        Proposals come from a generator seeded by (seed, iteration), so a run is
        reproducible and the refinement's random stream is untouched.
        """
        p, b = self.params, self.building
        pts, nrm = b.points, b.normals
        radius = p.nominal_viewing_distance_m
        theta = p.reinsertion_cost_exponent
        rng = np.random.default_rng([p.seed, self._current_iteration, 4])
        placed = list(kept)
        covered = covered.copy()
        skipped = np.zeros(len(pts), dtype=bool)
        inserted, attempts = [], 0
        while len(inserted) < count and attempts < 20 * count:
            attempts += 1
            uncovered = np.flatnonzero(~covered & ~skipped)
            if uncovered.size == 0:
                break
            tree = KDTree(pts[uncovered])
            density = tree.query_ball_point(pts[uncovered], radius, return_length=True)
            target = int(uncovered[int(np.argmax(density))])
            patch = uncovered[np.asarray(tree.query_ball_point(pts[target], radius), dtype=np.int64)]
            base = pts[target] + radius * nrm[target]
            _, s, vt = np.linalg.svd(b.covariance_from_frame(b.proposal_frame(base)))
            draws = rng.standard_normal((p.proposals_per_viewpoint, 3))
            candidates = np.vstack([base[None, :], base + draws @ (np.sqrt(s)[:, None] * vt)])
            candidates = candidates[b.clearance_ok(candidates)]
            best, best_score, best_visible = None, 0.0, None
            if len(candidates):
                d_nn = (KDTree(np.asarray(placed)).query(candidates)[0] if placed
                        else np.zeros(len(candidates)))
                for candidate, d in zip(candidates, d_nn):
                    visible = b.visible(candidate)
                    gain = int(np.count_nonzero(~covered[visible])) if visible.size else 0
                    if gain <= 0:
                        continue
                    score = gain / (2.0 * d + 1.0) ** theta
                    if score > best_score:
                        best, best_score, best_visible = candidate, score, visible
            if best is None:
                skipped[patch] = True
                continue
            covered[best_visible] = True
            inserted.append(best)
            placed.append(best)
        return inserted

    def _prune_now(self, iteration):
        """iteration is 0-based; the paper's t = iteration + 1."""
        p = self.params
        if p.prune_fraction_rho <= 0:
            return False
        t = iteration + 1
        # never after the final iteration; with extension blocks of t_p starting
        # after T, the last iteration of a block is never a multiple of t_p
        # when T is not (T = 20, t_p = 3)
        return t % p.prune_interval == 0 and t != self._last_iteration

    # -- Algorithm 1, lines 21-27 -----------------------------------------------------
    def refinement_sweep(self, positions, iteration):
        """Refine every viewpoint once, each scored against the configuration at the
        start of the iteration (coverage counts, own visible sets, tour neighbours)."""
        p = self.params
        n = len(positions)
        if not p.refinement:                       # ablation (Table 3): viewpoints stay where they are
            return positions.copy(), int((self.coverage_count(positions) > 0).sum())
        np.random.seed(iteration_seed(p.seed, iteration))
        standard_normals = [np.random.standard_normal((p.proposals_per_viewpoint, 3)) for _ in range(n)]
        own_visible = self.visible_sets(positions)
        coverage_count = self.coverage_count(positions)
        order, _ = final_tour(positions, p)        # the same open path as the reported tour
        previous, following = tour_neighbours(positions, order)
        tour_previous, tour_next = positions[previous], positions[following]
        new_positions = positions.copy()
        if self.pool:
            chunks = np.array_split(np.arange(n), p.worker_processes * 2)
            jobs = [(positions, own_visible, coverage_count, tour_previous, tour_next,
                     standard_normals, list(ch)) for ch in chunks if len(ch)]
            results = self.pool.map(_refine_in_worker, jobs)
        else:
            results = [refine_viewpoints(self.building, positions, own_visible, coverage_count,
                                         tour_previous, tour_next, standard_normals, range(n))]
        for indices, moved, moves in results:
            for j, m in zip(indices, moved):
                new_positions[j] = m
            self._moves += moves
        return new_positions, int((coverage_count > 0).sum())

    # -- the loop ----------------------------------------------------------------------
    def run(self):
        p = self.params
        t0 = time.time()
        np.random.seed(p.seed)
        start = np.random.choice(len(self.candidates), size=p.number_of_viewpoints, replace=False)
        positions = self.candidates[start]
        positions = positions[initial_visiting_order(positions)]
        best = {"count": int((self.coverage_count(positions) > 0).sum()),
                "positions": positions.copy(), "iteration": 0}
        initial = None
        if p.record_trace:
            init_order, init_length = final_tour(positions, p)
            initial = {"coverage_pct": 100.0 * best["count"] / len(self.building.points),
                       "path_length_m": init_length,
                       "viewpoints": positions[init_order].tolist()}
        history = []
        self._last_iteration = p.iterations
        for iteration in range(p.iterations):
            positions = self._iteration(positions, iteration, best, history)

        # Iteration extension: keep going in blocks of t_p iterations while the
        # best set of the new block STRICTLY DOMINATES the incumbent
        # (coverage >= and path <=, one of them strictly).
        iteration, extension_blocks = len(history), 0     # = T
        if p.extend_while_dominating:
            incumbent_path = final_tour(best["positions"], p)[1]
            while iteration + p.prune_interval <= p.max_iterations:
                block = {"count": -1, "positions": None, "iteration": None}
                self._last_iteration = iteration + p.prune_interval
                for it in range(iteration, iteration + p.prune_interval):
                    positions = self._iteration(positions, it, block, history)
                iteration += p.prune_interval
                block_path = final_tour(block["positions"], p)[1]
                if (block["count"] >= best["count"] and block_path <= incumbent_path
                        and (block["count"] > best["count"] or block_path < incumbent_path)):
                    best, incumbent_path = block, block_path
                    extension_blocks += 1
                    self.log(f"extension block accepted: coverage up to {block['count']}, path {block_path:.1f} m")
                else:
                    self.log(f"extension stopped at iteration {iteration}: block does not dominate")
                    break

        covered = self.coverage_count(best["positions"]) > 0
        point_index, _ = self.candidate_incidence()
        observable = np.zeros(len(self.building.points), dtype=bool)
        observable[point_index] = True
        order, length = final_tour(best["positions"], p)
        if self.pool:
            self.pool.shutdown()
        return {
            "parameters": asdict(p),
            "coverage_pct": 100.0 * covered.sum() / len(self.building.points),
            "coverage_pct_observable": 100.0 * covered[observable].sum() / observable.sum(),
            "path_length_m": length,
            "best_iteration": best["iteration"],
            "iterations_run": iteration,
            "extension_blocks_accepted": extension_blocks,
            "viewpoints": best["positions"][order].tolist(),
            "history": history,
            "runtime_s": time.time() - t0,
            **({"initial": initial} if initial is not None else {}),
        }

    def _iteration(self, positions, iteration, best, history):
        """One iteration of Algorithm 1 (refine, maybe prune); updates `best` in place."""
        p = self.params
        self._moves = []
        positions, _ = self.refinement_sweep(positions, iteration)
        moves = self._moves
        self._current_iteration = iteration
        if self._prune_now(iteration):
            positions = self.prune_and_reinsert(positions)
        count, state = int((self.coverage_count(positions) > 0).sum()), positions
        if count > best["count"]:
            best.update(count=count, positions=state.copy(), iteration=iteration + 1)
        history.append({"iteration": iteration + 1, "coverage_pct": 100.0 * count / len(self.building.points)})
        if p.record_trace:
            history[-1]["path_length_m"] = final_tour(state, p)[1]
            history[-1]["pruned"] = bool(self._prune_now(iteration))
        if p.record_moves:                         # refinement moves only; prune-and-reinsert is not motion
            m = np.array(moves, dtype=float).reshape(-1, 7)
            history[-1]["moves"] = {
                "viewpoints": len(m), "moved": int(m[:, 2].sum()),
                "tangential_sq_m2": float(m[:, 0].sum()), "normal_sq_m2": float(m[:, 1].sum()),
                "proposal_tangential_var_m2": float(m[:, 3].sum()), "proposal_normal_var_m2": float(m[:, 4].sum()),
                "tangential_at_clamp": int(m[:, 5].sum()), "normal_at_clamp": int(m[:, 6].sum())}
        live = {np.asarray(c, dtype=np.float64).tobytes() for c in positions}
        self._visible_cache = {k: v for k, v in self._visible_cache.items() if k in live}
        self.log(f"iteration {iteration + 1:2d}  coverage {history[-1]['coverage_pct']:.2f}%")
        return positions


# =============================================================================
# Command line
# =============================================================================
def main(argv=None):
    parser = argparse.ArgumentParser(description="Geometry-aware moving-viewpoint coverage path planning")
    parser.add_argument("--mesh", required=True, help="cleaned building mesh (.ply)")
    parser.add_argument("--surface-points", type=int, required=True,
                        help="surface sample size (area x 1.31 in the paper)")
    parser.add_argument("--viewpoints", type=int, required=True, help="number of viewpoints M")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=None, help="iteration limit T (default 20)")
    parser.add_argument("--workers", type=int, default=1, help="parallel worker processes")
    parser.add_argument("--reinsertion-theta", type=float, default=None,
                        help="theta_r for path-aware re-insertion (default 0.5; 0 = pure marginal gain)")
    parser.add_argument("--no-extension", action="store_true",
                        help="stop at T even if later blocks would dominate")
    parser.add_argument("--set", dest="assignments", action="append", default=[], metavar="NAME=VALUE",
                        help="override any MethodParameters field, e.g. --set proposal_scale=3.0 (repeatable)")
    parser.add_argument("--output", type=Path, default=None, help="write the result as JSON")
    args = parser.parse_args(argv)
    overrides = {"number_of_viewpoints": args.viewpoints, "seed": args.seed,
                 "worker_processes": args.workers}
    defaults = asdict(MethodParameters())
    for assignment in args.assignments:
        name, _, text = assignment.partition("=")
        if name not in defaults:
            parser.error(f"--set: unknown parameter {name!r}")
        kind = type(defaults[name])
        if kind is bool:
            if text.lower() not in ("1", "0", "true", "false"):
                parser.error(f"--set {name}: expected true/false, got {text!r}")
            overrides[name] = text.lower() in ("1", "true")
        else:
            overrides[name] = kind(text)
    if args.iterations is not None:
        overrides["iterations"] = args.iterations
    if args.reinsertion_theta is not None:
        overrides["reinsertion_cost_exponent"] = args.reinsertion_theta
    if args.no_extension:
        overrides["extend_while_dominating"] = False
    params = MethodParameters(**overrides)
    result = MovingViewpointPlanner(args.mesh, args.surface_points, params).run()
    print(f"coverage {result['coverage_pct']:.4f}%  (observable {result['coverage_pct_observable']:.4f}%)"
          f"  path {result['path_length_m']:.4f} m  best at iteration {result['best_iteration']}"
          f"  in {result['runtime_s']:.0f}s")
    if args.output:
        args.output.write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
