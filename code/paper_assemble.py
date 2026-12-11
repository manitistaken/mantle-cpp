"""Copy the paper's tables and figures from the generated outputs into one clean folder.

The scripts that make tables and figures write everything to rebuilt/generated/. This script
copies only what appears in the manuscript or its supplement into rebuilt/paper/, under the
names the paper uses (the README at the top of this repository lists them).
The stored copy of that folder is paper/ at the top of this repository.

    python paper_assemble.py                     # rebuilt/generated/ -> rebuilt/paper/
    python paper_assemble.py --skip-mesh-items   # leave out the items that need the meshes
    python paper_assemble.py --src DIR --dst DIR
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import paths as P

# (destination folder, destination name, source relative to the generated folder, file types,
#  needs the meshes, what it is)
MANIFEST = [
    # ---------------------------------------------------------------- main text
    ("main/figures", "Figure_1_overview", "final/F_flowchart", ("pdf", "png", "tif", "svg"), False,
     "Figure 1: overview of the method"),
    ("main/figures", "Figure_2_viewpoint_space", "final/F_viewpoint_space", ("pdf", "png", "tif"), True,
     "Figure 2: viewpoint space of the Easy building and its gaps"),
    ("main/figures", "Figure_3_local_geometry", "final/F_schematic_proposal", ("pdf", "png", "tif"), False,
     "Figure 3: marginal coverage and the proposal distribution at one viewpoint"),
    ("main/figures", "Figure_4_viewpoints_and_path_easy_90", "final/F_qualitative_easy_t90", ("pdf", "png", "tif"),
     True, "Figure 4: initial and returned viewpoints and path, Easy 90%, vs path-aware greedy 0.5"),
    ("main/figures", "Figure_5_path_vs_coverage", "final/F_frontier_path_vs_coverage", ("pdf", "png", "tif"), False,
     "Figure 5: path vs coverage, all baselines, six buildings"),
    ("main/figures", "Figure_6_stop_cost", "final/F_stopcost_vs_fiveshell", ("pdf", "png", "tif"), False,
     "Figure 6: stop-included path vs five-shell greedy against the stop cost c; break-even"),
    ("main/figures", "Figure_7_convergence_mushroom_98", "final/F_convergence_mushroom_t98", ("pdf", "png", "tif"),
     False, "Figure 7: convergence of the operators, Mushroom 98%"),
    ("main/tables", "Table_1_instances", "word/Table_1_instances", ("docx",), True,
     "Table 1: building instances, with the renders"),
    ("main/tables", "Table_1_instances", "tables/T1_instances", ("csv", "md"), False,
     "Table 1 as text (Features: the renders below)"),
    *[("main/tables/Table_1_renders", name, f"figures/buildings/{name}", ("png",), True,
       f"Table 1, Features column: {name}")
      for name in ("easy", "twin_towers", "concave", "elevator", "mushroom", "inside_out")],
    ("main/tables", "Table_2_main_results", "word/Table_2_main_results", ("docx",), False,
     "Table 2: the method vs the three greedy baselines, Easy and Mushroom"),
    ("main/tables", "Table_3_ablation_operators", "word/Table_3_ablation_operators", ("docx",), False,
     "Table 3: per-component ablations (local refinement, prune-and-reinsert)"),
    ("main/tables", "Table_4_ablation_refinement_axes", "word/Table_4_ablation_refinement_axes", ("docx",), False,
     "Table 4: proposal shape, recorded moves and refinement confined to one subspace"),
    ("main/tables", "Table_5_ablation_viewpoint_space", "word/Table_5_ablation_viewpoint_space", ("docx",), False,
     "Table 5: the method with and without a viewpoint space (candidate-free re-insertion)"),
    ("main/graphical_abstract", "Graphical_abstract", "final/Graphical_abstract", ("pdf", "tif", "png"), True,
     "Graphical abstract (separate submission file): Easy, 99% target, seed 42"),
    # ---------------------------------------------------------------- supplementary (cited as S1-S3)
    ("supplementary/tables", "Table_S1_all_buildings", "tables/T2d_stop_corrected_rth05", ("csv", "md"), False,
     "Supplementary Table S1: Table 2 for all six buildings (24 cells)"),
    ("supplementary/tables", "Table_S2_pure_gain_reinsertion", "tables/T2_master_rth0", ("csv", "md"), False,
     "Supplementary Table S2: the method with pure-gain re-insertion (theta_r = 0), all 24 cells"),
    ("supplementary/tables", "Table_S3_proposal_scale", "tables/T10_ablation_proposal_scale", ("csv", "md"), False,
     "Supplementary Table S3: proposal scale, sigma_min and sigma_max varied one at a time"),
    # ---------------------------------------------------------------- numbers quoted in the text
    ("text_numbers", "viewpoints_vs_baselines", "tables/T3_viewpoints", ("csv", "md"), False,
     "Sections 5.3 and 6: viewpoint counts of each baseline against the method"),
    ("text_numbers", "stopcost_win_rates", "tables/T4_stopcost", ("csv", "md"), False,
     "Sections 5.3, 6 and 7: share of cells won vs stop cost c"),
]


def assemble(src: Path, dst: Path, skip_mesh_items: bool = False):
    items = [m for m in MANIFEST if not (skip_mesh_items and m[4])]
    missing = [f"{s}.{e}" for _, _, s, exts, _, _ in items for e in exts if not (src / f"{s}.{e}").exists()]
    if missing:
        raise SystemExit("missing generated files:\n  " + "\n  ".join(missing))
    if dst.exists():
        shutil.rmtree(dst)
    for folder, stem, source, exts, _, _ in items:
        (dst / folder).mkdir(parents=True, exist_ok=True)
        for e in exts:
            shutil.copy2(src / f"{source}.{e}", dst / folder / f"{stem}.{e}")
    print(f"assembled {sum(len(m[3]) for m in items)} files ({len(items)} items) into {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=P.GENERATED)
    ap.add_argument("--dst", type=Path, default=P.PAPER)
    ap.add_argument("--skip-mesh-items", action="store_true")
    a = ap.parse_args()
    assemble(a.src, a.dst, a.skip_mesh_items)
