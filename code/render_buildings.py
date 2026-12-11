"""Render each of the six cleaned test meshes: the Features column of Table 1.

Writes rebuilt/generated/figures/buildings/<name>.png; paper_word_tables.py table1 places them in
Table 1, at 1.5 x 2.0 cm.

Rendering rotates the GEOMETRY, not the camera: ViewControl.set_front/set_up are
overridden by Open3D's automatic bounding-box fit and silently yield blank frames
for every view except the default. The default camera looks down -Z, i.e. at a
Z-up building's roof, so a -90 deg tilt about X turns it into an elevation, and an
azimuth about Z first chooses which facade faces the camera.

    python render_buildings.py
"""
import copy
import os

import numpy as np
import open3d as o3d

import paths as P

OUT = str(P.GENERATED / "figures" / "buildings")
os.makedirs(OUT, exist_ok=True)
DATA = str(P.MESHES)

# (mesh stem, display name, azimuth in degrees chosen to show the defining feature)
BUILDINGS = [
    ("easy_building_clean", "easy", 25),
    ("twin_towers_clean", "twin_towers", 25),
    ("concave_building_clean", "concave", 25),
    ("elevator_building_clean", "elevator", 25),
    ("inside_out_building_clean", "inside_out", 25),
    ("mushroom_building_clean", "mushroom", 25),
]
W, H = 800, 1150


def render(stem, name, azim_deg):
    path = os.path.join(DATA, f"{stem}.ply")
    if not os.path.exists(path):
        print(f"  {name}: mesh missing")
        return None
    mesh = o3d.io.read_triangle_mesh(path)
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.62, 0.66, 0.72])
    rot = o3d.geometry.get_rotation_matrix_from_axis_angle
    R = rot([-np.pi / 2, 0.0, 0.0]) @ rot([0.0, 0.0, np.radians(azim_deg)])
    out = os.path.join(OUT, f"{name}.png")
    vis = None
    try:
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=W, height=H)
        g = copy.deepcopy(mesh)
        g.rotate(R, center=mesh.get_center())
        vis.add_geometry(g)
        opt = vis.get_render_option()
        opt.background_color = np.asarray([1.0, 1.0, 1.0])
        opt.mesh_show_back_face = True
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(out, do_render=True)
        vis.destroy_window()
        print(f"  buildings/{name}.png")
        return out
    except Exception as exc:
        print(f"  {name}: render failed ({exc})")
        try:
            if vis is not None:
                vis.destroy_window()
        except Exception:
            pass
        return None


def main():
    print("building renders:")
    missing = [n for s, n, a in BUILDINGS if render(s, n, a) is None]
    if missing:
        raise SystemExit(f"not rendered: {', '.join(missing)}")


if __name__ == "__main__":
    main()
