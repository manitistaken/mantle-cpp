"""Delete sealed interior geometry from a building mesh, once, at the source.

WHY. twin_towers.ply carries interior structure inside the flared crowns:
12.92% of a 65,000-point sample (8,401 points, z median 134.8 m) lies on surface
that has NO line of sight to the outside world. Both the greedy baseline and the
sliding local search put cameras in those cavities -- 15-18% and 12-14% of their
cameras respectively -- and score ~10 coverage points on surface no drone could
ever photograph. Neither existing guard stops it: BVH occlusion gives an interior
camera clear line of sight to interior surface, and back-face culling passes
because an interior wall's normal faces into the cavity the camera occupies.

Fixing it here rather than at sampling time matters for a second reason. Interior
triangles absorb part of the uniform surface sample, so sampling N points from a
contaminated mesh silently lowers the density on the exterior surface that is
actually being inspected -- which makes coverage percentages incomparable between
instances. Removing the geometry restores a clean area-to-density relation.

TEST. For each triangle, offset off the centroid along +normal and -normal and
fire N_DIRS rays from each. Keep the triangle if ANY ray from EITHER side escapes
to infinity. An exterior wall survives on its outward face; a sealed interior
floor escapes from neither. Conservative: a triangle needs zero escaping
directions anywhere to be deleted, so a deeply recessed but open surface is kept.

    python clean_mesh.py <in.ply> [out.ply]

Prints the surface area before and after, which is what the point budget should
be rescaled by to hold sampling density constant.

OUTWARD ORIENTATION. `orient_triangles` makes the winding consistent but picks
the sign arbitrarily, and nothing downstream can see the difference: candidates
are offset along the normal, back-face culling compares the camera with the same
normal, so a mesh wound inward everywhere passes every test with its whole
viewpoint space inside the building (the Elevator mesh came out of the sealed-
triangle removal wound inward). After the sealed triangles are removed, each
connected component is therefore tested by ray-crossing parity just off each
triangle's centroid along +normal and -normal, and flipped as a whole when more
of its area faces in than out. The mesh is not watertight, so parity is a
vote over many directions, not a proof; it agrees with three other tests
(roof normals up, wall normals away from the axis, positive enclosed volume).
"""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

N_DIRS = 64
EPS = 1e-3


def _dirs(n):
    """Roughly uniform directions on the sphere (Fibonacci)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi),
                     np.sin(th) * np.sin(phi),
                     np.cos(phi)], axis=1).astype(np.float32)


def sealed_triangles(mesh, n_dirs=N_DIRS, eps=EPS):
    """Boolean mask: True where a triangle has no line of sight out, either side."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    tris = np.asarray(mesh.triangles)
    verts = np.asarray(mesh.vertices)
    cent = verts[tris].mean(axis=1).astype(np.float32)
    mesh.compute_triangle_normals()
    tn = np.asarray(mesh.triangle_normals).astype(np.float32)

    escapes = np.zeros(len(tris), dtype=np.int32)
    for sign in (1.0, -1.0):
        origin = cent + sign * eps * tn
        for d in _dirs(n_dirs):
            rays = np.hstack([origin + eps * d,
                              np.tile(d, (len(origin), 1))]).astype(np.float32)
            hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            escapes += np.isinf(hit)
    return escapes == 0


def _outside(scene, q, n_dirs=N_DIRS):
    """True where a point is outside by majority ray-crossing parity (even count)."""
    odd = np.zeros(len(q))
    for d in _dirs(n_dirs):
        rays = np.hstack([q, np.tile(d, (len(q), 1))]).astype(np.float32)
        odd += scene.count_intersections(o3d.core.Tensor(rays)).numpy() % 2
    return odd / n_dirs < 0.5


def orient_outward(mesh, eps=0.05):
    """Flip every connected component whose area faces mostly INTO the building.
    Returns [(component, triangles, area m2, outward %, inward %, flipped)]."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    tris = np.asarray(mesh.triangles)
    verts = np.asarray(mesh.vertices)
    cross = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    normal = cross / np.maximum(2 * area, 1e-12)[:, None]
    cent = verts[tris].mean(axis=1)
    plus = _outside(scene, cent + eps * normal)
    minus = _outside(scene, cent - eps * normal)
    out, inward = plus & ~minus, ~plus & minus
    label = np.asarray(mesh.cluster_connected_triangles()[0])
    flip = np.zeros(len(tris), dtype=bool)
    report = []
    for c in np.unique(label):
        m = label == c
        a_out, a_in = area[m & out].sum(), area[m & inward].sum()
        f = a_in > a_out
        flip |= m & f
        report.append((int(c), int(m.sum()), float(area[m].sum()), 100 * a_out / area[m].sum(),
                       100 * a_in / area[m].sum(), bool(f)))
    if flip.any():
        tris = tris.copy()
        tris[flip] = tris[flip][:, [0, 2, 1]]
        mesh.triangles = o3d.utility.Vector3iVector(tris)
    return report


def main(src, dst=None):
    src = Path(src)
    dst = Path(dst) if dst else src.with_name(src.stem + "_clean.ply")

    mesh = o3d.io.read_triangle_mesh(str(src))
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    # consistent winding, so back-face culling downstream means what it says
    mesh.orient_triangles()
    mesh.compute_vertex_normals()

    n_tri0 = len(mesh.triangles)
    area0 = mesh.get_surface_area()
    print(f"in : {src.name}")
    print(f"     {len(mesh.vertices)} verts  {n_tri0} tris  area {area0:.1f} m2  "
          f"watertight={mesh.is_watertight()}")

    sealed = sealed_triangles(mesh)
    print(f"     sealed triangles: {int(sealed.sum())} / {n_tri0} "
          f"({sealed.mean()*100:.2f}%)")
    if sealed.any():
        cz = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].mean(axis=1)[sealed][:, 2]
        print(f"     sealed z: median {np.median(cz):.1f}  "
              f"range {cz.min():.1f}..{cz.max():.1f}")

    mesh.remove_triangles_by_mask(sealed)
    mesh.remove_unreferenced_vertices()
    report = orient_outward(mesh)
    for c, n, a, po, pi, f in report:
        print(f"     component {c}: {n} tris, {a:.0f} m2, faces out {po:.1f}% / in {pi:.1f}%"
              f"{'  -> FLIPPED' if f else ''}")
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()

    area1 = mesh.get_surface_area()
    print(f"out: {dst.name}")
    print(f"     {len(mesh.vertices)} verts  {len(mesh.triangles)} tris  "
          f"area {area1:.1f} m2  watertight={mesh.is_watertight()}")
    print(f"     area removed: {area0-area1:.1f} m2 ({(area0-area1)/area0*100:.2f}%)")
    print(f"     density-matched point budget at 1.31 pts/m2: {round(area1*1.31):,}")

    o3d.io.write_triangle_mesh(str(dst), mesh)
    print(f"wrote {dst}")
    return dst


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
