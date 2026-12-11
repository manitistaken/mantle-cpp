"""Measure the size and surface area of each building mesh for Table 1.

The meshes cannot be redistributed, so their measurements are stored in results/mesh_stats.json
and Table 1 is built from that file. Run this only to re-measure meshes you rebuilt yourself
(see meshes/README.md):

    python measure_meshes.py                  # meshes/*.ply -> results/mesh_stats.json
    python measure_meshes.py --meshes DIR
"""
import argparse
import json
from pathlib import Path

import open3d as o3d

import paths as P
from run_experiments import BUILDINGS


def measure(mesh_dir: Path) -> dict:
    stats = {}
    for b, (mesh, _) in BUILDINGS.items():
        m = o3d.io.read_triangle_mesh(str(mesh_dir / mesh))
        stats[b] = {"mesh": mesh,
                    "extent_m": [float(x) for x in m.get_axis_aligned_bounding_box().get_extent()],
                    "surface_area_m2": float(m.get_surface_area())}
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", type=Path, default=P.MESHES)
    a = ap.parse_args()
    out = P.ROOT / "results" / "mesh_stats.json"
    out.write_text(json.dumps(measure(a.meshes), indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
