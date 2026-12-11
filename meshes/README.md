# Building meshes (not included)

The six buildings are objects of the "Skyscrapers pack" by assetfactory on Sketchfab
(<https://sketchfab.com/3d-models/skyscrapers-pack-06b793fc615745a5843a68ee7ce7d9ef>), published under
the Sketchfab Free Standard licence (<https://sketchfab.com/licenses>). That licence does not permit
redistributing the models, or files derived from them, as stand-alone files. This repository therefore
contains no mesh, no cleaned mesh and no point sample drawn from one. Renders, figures and results made
with the models are included.

**Nothing in this folder is needed to rebuild the tables and Figures 1, 3, 5, 6 and 7**: they are
computed from the stored results in `results/` (`python reproduce.py`). The meshes are needed only to
render Table 1's building images, Figures 2 and 4 and the graphical abstract, or to run MANTLE and
the baselines again.

## Paper building to pack object

| Paper name | Pack object | Cleaned mesh (in this folder) | Extents W × D × H (m) | SHA-256 of the mesh the paper used |
|---|---|---|---|---|
| Easy | Skyscraper3 | `easy_building_clean.ply` | 28.6 × 28.6 × 169.1 | `b1743ba197ffd125eb7dac1e7d987f6b8e6dab65634813886214ac98bbf7a179` |
| Twin Towers | Skyscraper2 | `twin_towers_clean.ply` | 68.1 × 57.9 × 152.4 | `d3b71ed4b81187cc51b114a9ecc9c1cd6fd60148246cd63fa5649b8245660fae` |
| Concave | Skyscraper7 | `concave_building_clean.ply` | 89.2 × 33.4 × 173.1 | `77bcf0fd82a55f312adc731abe606d93d6c983e9ec7f23c960258dd0aa9c7536` |
| Elevator | Skyscraper1 | `elevator_building_clean.ply` | 67.7 × 36.4 × 147.3 | `9f70f8d09ec5500419be49b1d00a4df4ab638fac86de70f6ff0b1c1995dcb1ad` |
| Mushroom | Skyscraper4 | `mushroom_building_clean.ply` | 100.3 × 39.2 × 172.2 | `f80337343ae3ceb786d825cc048c050555ebbe606d24323115981a91da56e570` |
| Inside-out | Skyscraper6 | `inside_out_building_clean.ply` | 56.1 × 56.1 × 182.3 | `1be44090a2501dfb34bc7d1b8233cc6f8d62ba056c2f1cc1a064871c064714cc` |

Skyscraper5 is not used. Exact extents and surface areas of the paper's meshes are in
`results/mesh_stats.json`.

## Rebuilding the meshes

1. Download the pack from the Sketchfab page above (a free account is needed) and unpack it.
2. Run, from the `code/` folder:

       python make_meshes.py "path/to/source/09_ Skyscrapers/Skyscrapers.obj"

   For each building this takes the pack object, turns it z-up, applies the scale and offset that
   match the paper's mesh (`FIT` in `make_meshes.py`), removes sealed interior surface and orients
   every part outward (`clean_mesh.py`). It writes `<name>_clean.ply` here and prints whether its
   SHA-256 matches the table above.
3. The first run on each building draws a surface sample and stores it in `meshes/cache/`.

## How close a rebuilt mesh comes

- **Easy and Twin Towers** are the pack objects, scaled and moved. Their geometry matches the paper's
  meshes to within a millimetre, but the files are not identical: the paper's meshes have slightly
  different vertex and triangle lists (Easy: 22,811 vertices and 45,466 triangles, against 23,200 and
  46,244 rebuilt), for reasons that were not recorded.
- **Concave, Elevator, Mushroom and Inside-out** were edited by hand in Blender before cleaning, and
  the edits were not recorded. Their rebuilt meshes match in footprint but differ locally (largest
  vertex distance 6.5 m, 13.2 m, 10.0 m and 24.3 m) and are up to 3 m lower.
- **The surface sample follows the triangle list.** The sampler is seeded (seed 42) and reproduces the
  paper's sample exactly from the paper's mesh, but any change in the triangle list gives a different
  sample. Even the rebuilt Easy therefore scores coverage on different points from the reported runs.

### Measured effect

MANTLE's budget and every greedy ladder were re-derived on the rebuilt Easy and Mushroom meshes,
and MANTLE was run with seeds 42, 43 and 44 at the 90% target, as in the paper. Δ path is
MANTLE's path relative to the matched-coverage baseline (path-aware greedy trimmed as in the paper),
as mean ± standard deviation over the three seeds; negative means MANTLE's path is shorter.

| Cell | Coverage (%) | Path (m) | Δ single-shell | Δ five-shell | Δ path-aware 0.5 | Δ path-aware 1.0 |
|---|---|---|---|---|---|---|
| Easy 90%, paper meshes | 88.70 ± 0.08 | 1536 ± 20 | −9.1 ± 1.2% | −9.2 ± 1.7% | −3.4 ± 1.3% | −3.2 ± 1.5% |
| Easy 90%, rebuilt | 89.05 ± 0.12 | 1556 ± 19 | −9.0 ± 2.3% | −8.9 ± 1.1% | −1.7 ± 1.2% | +2.0 ± 0.4% |
| Mushroom 90%, paper meshes | 86.74 ± 0.14 | 3954 ± 50 | −9.9 ± 0.7% | −8.9 ± 0.5% | −1.3 ± 0.6% | +3.1 ± 0.7% |
| Mushroom 90%, rebuilt | 86.79 ± 0.17 | 3993 ± 28 | −9.7 ± 0.7% | −9.2 ± 1.5% | +0.4 ± 0.9% | +2.2 ± 0.1% |

With a per-viewpoint stop cost c, Δ path against path-aware greedy (θ = 0.5 / 1.0) is:

| Cell | c = 2 m, paper | c = 2 m, rebuilt | c = 10 m, paper | c = 10 m, rebuilt |
|---|---|---|---|---|
| Easy 90% | −6.1% / −11.9% | −5.7% / −9.5% | −10.8% / −24.5% | −12.4% / −25.1% |
| Mushroom 90% | −4.3% / −8.1% | −2.8% / −8.2% | −9.2% / −22.8% | −8.0% / −22.2% |

Exact reproduction of the reported numbers needs the original meshes; the stored results in `results/`
are those numbers.
