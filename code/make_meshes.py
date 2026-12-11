"""Rebuild the six building meshes from the Sketchfab "Skyscrapers pack" (see meshes/README.md).

The meshes cannot be redistributed. This script rebuilds them from your own download of the pack:

    python make_meshes.py "path/to/Skyscrapers.obj"

For each building it takes the pack object, turns it z-up (as Blender's OBJ import does), applies
the scale and offset that match the paper's mesh, writes meshes/<name>_raw.ply and cleans it with
clean_mesh.py into meshes/<name>_clean.ply, the file the experiments read. It then prints each
cleaned mesh's SHA-256 next to the one the paper used.

No rebuilt file matches the paper's byte for byte. Easy and Twin Towers match its geometry to
within a millimetre but have slightly different vertex and triangle lists; the other four meshes were
edited by hand in Blender before cleaning and those edits were not recorded, so their rebuilt versions
differ (by up to 24 m at single vertices). Any difference in the triangle list gives a different
surface sample, so results come out close to, not equal to, the paper's
(meshes/README.md gives a measured example).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

import clean_mesh
import paths as P

# building: (pack object, scale x/y/z, offset x/y/z in m, cleaned mesh, SHA-256 of the paper's cleaned mesh)
FIT = {
    "easy": ("Skyscraper3", (1.0979, 1.0979, 1.0979), (76.61, 0, 0), "easy_building_clean.ply",
             "b1743ba197ffd125eb7dac1e7d987f6b8e6dab65634813886214ac98bbf7a179"),
    "twin": ("Skyscraper2", (1.0979, 1.0979, 1.0979), (149.10, 0, 0.25), "twin_towers_clean.ply",
             "d3b71ed4b81187cc51b114a9ecc9c1cd6fd60148246cd63fa5649b8245660fae"),
    "concave": ("Skyscraper7", (1.0979, 1.0979, 1.1081), (-255.30, 0.54, -1.19), "concave_building_clean.ply",
                "77bcf0fd82a55f312adc731abe606d93d6c983e9ec7f23c960258dd0aa9c7536"),
    "elevator": ("Skyscraper1", (1.0979, 1.0979, 1.1061), (238.72, 0.40, -1.19), "elevator_building_clean.ply",
                 "9f70f8d09ec5500419be49b1d00a4df4ab638fac86de70f6ff0b1c1995dcb1ad"),
    "mushroom": ("Skyscraper4", (1.0979, 1.0979, 1.1180), (0, 1.17, -1.19), "mushroom_building_clean.ply",
                 "f80337343ae3ceb786d825cc048c050555ebbe606d24323115981a91da56e570"),
    "inside_out": ("Skyscraper6", (1.0979, 1.0979, 1.1040), (-156.27, 0, -1.19), "inside_out_building_clean.ply",
                   "1be44090a2501dfb34bc7d1b8233cc6f8d62ba056c2f1cc1a064871c064714cc"),
}


def read_objects(path, wanted):
    """Vertices of the whole OBJ file and the triangles of each wanted object."""
    verts, faces, current = [], {w: [] for w in wanted}, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("o "):
                current = line[2:].strip()
            elif line.startswith("f ") and current in faces:
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                faces[current] += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    return np.asarray(verts), faces


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(pack_obj):
    verts, faces = read_objects(pack_obj, [f[0] for f in FIT.values()])
    P.MESHES.mkdir(exist_ok=True)
    for name, (obj, scale, offset, clean_name, expected) in FIT.items():
        tri = np.asarray(faces[obj])
        if tri.size == 0:
            sys.exit(f"object {obj} not found in {pack_obj}")
        used = np.unique(tri)
        remap = -np.ones(len(verts), dtype=int)
        remap[used] = np.arange(len(used))
        v = verts[used]
        v = np.c_[v[:, 0], -v[:, 2], v[:, 1]] * np.asarray(scale) + np.asarray(offset)   # y-up -> z-up
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(remap[tri]))
        raw = P.MESHES / clean_name.replace("_clean.ply", "_raw.ply")
        o3d.io.write_triangle_mesh(str(raw), mesh)
        print(f"{name}: {obj}, {len(v)} vertices -> cleaning (a few minutes) ...", flush=True)
        clean_mesh.main(str(raw), str(P.MESHES / clean_name))
        got = sha256(P.MESHES / clean_name)
        print(f"{name}: {'identical to' if got == expected else 'differs from'} the paper's mesh "
              f"(SHA-256 {got[:12]}..., paper {expected[:12]}...)\n", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
