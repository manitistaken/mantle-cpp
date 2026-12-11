"""Where every input and output lives. All scripts take their folders from here.

    results/             the stored run outputs: the input of every table and figure (read only)
    results/analysis/    the per-run comparison tables derived from them, as stored
    paper/               the stored tables and figures of the paper
    meshes/              the six building meshes (not distributed; see meshes/README.md)
    rebuilt/             everything the scripts write: analysis/, generated/ and paper/;
                         reproduce.py compares rebuilt/ against results/analysis/ and paper/
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))   # RESULTS_DIR: analyse your own runs
PUBLISHED_ANALYSIS = ROOT / "results" / "analysis"
PUBLISHED_PAPER = ROOT / "paper"
MESHES = ROOT / "meshes"

REBUILT = ROOT / "rebuilt"
ANALYSIS = REBUILT / "analysis"        # written by analyse_results.py, read by the table and figure scripts
GENERATED = REBUILT / "generated"      # every table and figure the scripts make
PAPER = REBUILT / "paper"              # the subset that goes in the manuscript (paper_assemble.py)
