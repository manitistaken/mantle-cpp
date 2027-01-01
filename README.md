# MANTLE: geometry-aware moving-viewpoint coverage path planning

Code and stored results for MANTLE. The code in this repository was written by Manit Agarwal. The method is
the joint work of all the authors of the paper, which is available as a preprint:
<https://engrxiv.org/preprint/view/6532>.

MANTLE plans where a drone should stop to photograph a building's façades and in which order to
visit those stops. It places a fixed number of camera viewpoints around the building and moves each one
continuously, guided by the local shape of the façade, so that the set covers as much of the surface as
possible while the flight path stays short. The paper compares it with three greedy planners on six
building models.

The greedy planners are the baselines. They choose from fixed candidate positions set at given
distances from the façade, adding one viewpoint at a time: each time, the one that sees the most
surface not yet covered (the path-aware variant discounts candidates far from those already chosen).
Because a greedy planner only ever adds, one run gives its selection at every viewpoint count. This
sequence is called a ladder, and each viewpoint count is a rung.

This repository lets you

1. **rebuild every table, number and five of the seven figures from the stored results**, and check
   them against the stored copies in `paper/` (about 10 minutes, no 3D models needed);
2. rebuild the remaining figures and re-run the experiments, once you have the building models
   (they cannot be redistributed; see [`meshes/README.md`](meshes/README.md));
3. run MANTLE on a building of your own.

## Contents

| Folder or file | What it holds |
|---|---|
| `reproduce.py` | One command: rebuilds the paper's tables and figures, then checks them |
| `paper/` | The paper's tables and figures |
| `results/final/` | Runs of MANTLE: 6 buildings × 4 coverage targets × 3 seeds × 2 re-insertion rules |
| `results/baselines/` | Runs of the greedy planners: one "ladder" per building and planner (one row per budget) |
| `results/ablations/` | The ablation runs (Tables 3–5, S3) |
| `results/trace/`, `results/moves/` | Re-runs that also record each iteration (Figures 4 and 7, Table 4) |
| `results/graphical_abstract/` | The recorded viewpoint tracks drawn in the graphical abstract |
| `results/budgets.json` | The number of viewpoints M per building and coverage target |
| `results/mesh_stats.json` | Size and surface area of each building model (Table 1) |
| `results/analysis/` | Per-run tables derived from the runs above (rebuilt and checked by `reproduce.py`) |
| `code/` | MANTLE, the baselines, the analysis and one script per table or figure |
| `meshes/` | Where the building models go (not included; how to obtain them) |
| `rebuilt/` | Everything the scripts write (created when you run them) |

## Quick start: rebuild and check the paper (no programming needed)

1. **Install Python.** The simplest route is [Miniconda](https://docs.conda.io/en/latest/miniconda.html).
   Then, in a terminal opened in this folder:

       conda env create -f environment.yml
       conda activate mantle

   (Without conda: Python 3.12 and `pip install numpy==1.26.4 scipy==1.17.1 open3d==0.19.0
   matplotlib==3.10.8 pillow==12.2.0 python-docx==1.2.0`.)

2. **Run**

       python reproduce.py

   It prints one line per step. When it finishes it compares what it built with the stored files:

       compared 38 stored files with their rebuilt copies: 38 identical, 0 different
       (16 files need the meshes and were not checked; see meshes/README.md)

3. **Look at the results** in `rebuilt/paper/`: the same layout and file names as `paper/`.

The figures use the Arial font; without it matplotlib substitutes another font and the figure files
will not be byte-identical (the numbers are unaffected).

## Where each table and figure comes from

All scripts are in `code/`; `reproduce.py` runs them in the right order. "Meshes" marks the items that
need the building models.

| Paper item | File in `paper/` | Made by |
|---|---|---|
| Table 1 (buildings), CSV and Markdown | `main/tables/Table_1_instances` | `paper_tables.py` |
| Table 1 as in the manuscript (Word) | `main/tables/Table_1_instances.docx` | `render_buildings.py` → `paper_word_tables.py table1` (meshes) |
| Table 1 building pictures | `main/tables/Table_1_renders/` | `render_buildings.py` (meshes) |
| Table 2 (main results) | `main/tables/Table_2_main_results.docx` | `analyse_results.py` → `paper_word_tables.py` |
| Tables 3–5 (ablations) | `main/tables/Table_3...5_*.docx` | `analyse_results.py` → `paper_word_tables.py` |
| Table S1 (all buildings) | `supplementary/tables/Table_S1_all_buildings` | `analyse_results.py` → `paper_word_tables.py` |
| Tables S2, S3 | `supplementary/tables/` | `analyse_results.py` → `paper_tables.py` |
| Numbers quoted in the text | `text_numbers/` | `paper_tables.py` |
| Figure 1 (overview) | `main/figures/Figure_1_overview` | `plot_flowchart.py` |
| Figure 2 (viewpoint space) | `main/figures/Figure_2_viewpoint_space` | `plot_viewpoint_space.py` (meshes) |
| Figure 3 (local geometry) | `main/figures/Figure_3_local_geometry` | `plot_schematic_proposal.py` |
| Figure 4 (viewpoints and path) | `main/figures/Figure_4_viewpoints_and_path_easy_90` | `plot_qualitative.py` (meshes) |
| Figure 5 (path vs coverage) | `main/figures/Figure_5_path_vs_coverage` | `paper_tables.py` |
| Figure 6 (stop cost) | `main/figures/Figure_6_stop_cost` | `plot_stopcost_vs_fiveshell.py` |
| Figure 7 (convergence) | `main/figures/Figure_7_convergence_mushroom_98` | `plot_convergence.py` |
| Graphical abstract | `main/graphical_abstract/` | `plot_graphical_abstract.py` (meshes) |

## With the building models

Obtain and rebuild the models as described in [`meshes/README.md`](meshes/README.md). Then

    python reproduce.py --with-meshes

also rebuilds the building pictures and the Word copy of Table 1, Figures 2 and 4 and the graphical
abstract. Rebuilt models are not identical to the paper's, so re-running the experiments on them gives
slightly different numbers (measured in `meshes/README.md`); the stored results in `results/` are the
paper's numbers.

To run the experiments again (from `code/`; about 3.5 hours in total on a 12-thread laptop, written
to `rebuilt/runs/`):

    python run_experiments.py baselines budgets final     # greedy ladders, budgets, the 144 main runs
    python run_experiments.py ablations ablations_rth05   # the ablation runs
    python run_experiments.py trace moves                 # the recorded re-runs
    set RESULTS_DIR=..\rebuilt\runs                       # Windows; on Linux/macOS: export RESULTS_DIR=../rebuilt/runs
    python analyse_results.py                             # tables from your runs, in rebuilt/analysis/

## MANTLE on your own building

`code/the_method.py` is self-contained (numpy, scipy, Open3D). Given a closed, outward-facing triangle
mesh in metres with z up (`code/clean_mesh.py` removes sealed interior surface and orients it):

    python the_method.py --mesh my_building.ply --surface-points 30000 --viewpoints 200 --workers 8 --output plan.json

`--surface-points` sets how finely the surface is sampled (the paper uses 1.31 points per m² of
surface); `--viewpoints` is the number of stops M. `plan.json` holds the viewpoints in visiting order,
the coverage and the path length. Every parameter of MANTLE is listed, with its symbol in the paper,
at the top of `the_method.py` (`MethodParameters`); any of them can be changed with
`--set name=value`. `code/baselines.py` runs the greedy planners on the same model.

## For programmers

### How the code fits together

The code runs in four stages; each reads what the previous one wrote.

1. **Experiments** (need the meshes). `run_experiments.py` runs MANTLE (`the_method.py`) and the
   greedy baselines (`baselines.py`) and writes one file per run to `results/`.
2. **Analysis.** `analyse_results.py` compares each run of MANTLE with the greedy baselines at
   matched coverage: on each greedy ladder it finds the first rung with at least MANTLE's coverage
   and compares path lengths there. It writes per-run tables (CSV) to `rebuilt/analysis/`; the stored
   copy is `results/analysis/`.
3. **Tables and figures.** `paper_tables.py`, `paper_word_tables.py` and the `plot_*.py` and `render_*.py`
   scripts write to `rebuilt/generated/`.
4. **Assembly and check.** `paper_assemble.py` copies the paper's files into `rebuilt/paper/` under the
   paper's names; `reproduce.py` runs stages 2 to 4 and compares the result with `paper/`.

| Module | Role |
|---|---|
| `the_method.py` | MANTLE (Algorithm 1). `MethodParameters` holds every tunable, named after the paper's symbols; `Building` is the visibility model; `MovingViewpointPlanner.run()` returns a result dict. Section, equation and algorithm-line numbers in comments are the paper's. |
| `baselines.py` | Single-shell, five-shell and path-aware greedy on the same visibility model, plus trimming. One greedy run yields a whole ladder (the selection after every budget). |
| `run_experiments.py` | The experiment queue: buildings, targets, seeds and ablation arms, as constants at the top. Skips runs whose output exists, so it can be stopped and resumed. |
| `analyse_results.py` | Matches each run to the greedy ladders at equal coverage and writes the per-run and summary CSVs. |
| `paper_tables.py`, `paper_word_tables.py` | Format the CSVs as the paper's tables (CSV + Markdown, and Word). |
| `plot_*.py`, `render_*.py` | One script per figure; `plot_style.py` holds the shared style. |
| `paths.py` | Every input and output folder. No other file hard-codes a path. |
| `make_meshes.py`, `clean_mesh.py`, `measure_meshes.py` | Rebuild, clean and measure the building models. |

### Result files

- `results/final/{building}_t{target}_{arm}_s{seed}.json`: one run of MANTLE. Keys:
  `parameters` (every `MethodParameters` field; some runs also list switches the code no longer has,
  all at their defaults), `coverage_pct` (share of all surface points seen), `coverage_pct_observable`
  (share of the points visible from anywhere in the viewpoint space), `path_length_m`, `viewpoints`
  (x, y, z in visiting order), `history` (coverage per iteration), `best_iteration`, `iterations_run`,
  `extension_blocks_accepted`, `runtime_s`.
- `results/baselines/{building}__{ss|ms|pa05|pa10}.jsonl`: one greedy ladder, one JSON row per budget
  (`budget`, `coverage_pct`, `coverage_pct_observable`, `path_length_m`, `trimmed_*`, `exhausted`);
  `_picks.npz` holds, for every pick in order, its position and the indices of the surface points it
  sees (no building geometry); `_manifest.json` holds the settings.
- `results/analysis/*.csv`: derived, one row per run or per cell; column names are self-describing
  (`*_adv` = MANTLE's path relative to that baseline at matched coverage, in %).

### Determinism

All randomness comes from numpy, re-seeded from `(seed, iteration)`, and the proposals of an iteration
are drawn before any parallel work, so a run gives the same result for any `--workers`. A run on the
same mesh and the same surface sample (`meshes/cache/*.npz`) reproduces the stored result exactly.
Figures are byte-stable because `reproduce.py` fixes `SOURCE_DATE_EPOCH`; Word files store their
creation time and are compared by content.

### Extending

- **Another building:** add it to `BUILDINGS` in `run_experiments.py` (mesh file and surface-point
  count, about 1.31 per m²) and run the `baselines`, `budgets` and `final` phases.
- **Another baseline:** add a `(name, shells, theta)` entry to `BASELINES`, or write a planner that
  returns viewpoint positions and score them with `Building.visible` and `final_tour`, so that it is
  compared on the same model.
- **Another setting of MANTLE:** `--set name=value` on the command line, or a new arm (a dict of
  overrides) in `ABLATION_ARMS`.
- **Your own runs in the tables:** `RESULTS_DIR=<folder> python analyse_results.py`.

## Licence

- Code (`code/`, `reproduce.py`): MIT licence, see [`LICENSE`](LICENSE).
- Results, tables, figures and documentation: Creative Commons Attribution 4.0 International
  (CC BY 4.0), see [`LICENSE-CC-BY-4.0.md`](LICENSE-CC-BY-4.0.md).
- The building models are not part of this repository and are not covered by these licences
  (Sketchfab Free Standard licence; see `meshes/README.md`).

## Citation

If you use this code or these results, please cite this repository (archived on Zenodo:
<https://doi.org/10.5281/zenodo.25865083>; details in [`CITATION.cff`](CITATION.cff))
and the paper (preprint: <https://engrxiv.org/preprint/view/6532>).

## Funding

The authors acknowledge the financial support received from IIT Delhi and the University of Exeter under the Joint Seed Money Funding Scheme (MFIRP), with Project No. MI03082.

## Contact

Questions, bug reports and collaboration: open an issue on GitHub, or email Manit Agarwal
(manit.agarwal21@gmail.com).
