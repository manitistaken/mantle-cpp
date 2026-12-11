"""Rebuild the paper's tables and figures from the stored results and check them.

    python reproduce.py                 # everything that needs no meshes (about 10 minutes)
    python reproduce.py --with-meshes   # also the items that need the building meshes (meshes/README.md)
    python reproduce.py --check-only    # only compare rebuilt/ with the stored files

Every output goes to rebuilt/. The script then compares
  rebuilt/analysis/  with  results/analysis/   (the derived per-run tables)
  rebuilt/paper/     with  paper/              (the tables and figures of the paper)
byte for byte; text files (CSV, Markdown, SVG, JSON) ignore line endings, which differ between
operating systems, and Word files are compared by their contents, since a .docx also stores the
time it was written. A fixed source date makes the PDF and SVG files byte-stable. Each step's output is
kept in rebuilt/logs/.
"""
import argparse
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
REBUILT = ROOT / "rebuilt"
sys.path.insert(0, str(CODE))
from paper_assemble import MANIFEST  # noqa: E402

# (step name, script and arguments, time limit in seconds, needs the meshes)
STEPS = [
    ("derived tables from the stored runs", ["analyse_results.py"], 900, False),
    ("paper tables and Figure 5", ["paper_tables.py"], 600, False),
    ("Figure 1 (overview)", ["plot_flowchart.py"], 300, False),
    ("Figure 3 (local geometry; slowest step)", ["plot_schematic_proposal.py"], 1200, False),
    ("Figure 6 (stop cost)", ["plot_stopcost_vs_fiveshell.py"], 300, False),
    ("Figure 7 (convergence)", ["plot_convergence.py"], 300, False),
    ("Word tables 2-5", ["paper_word_tables.py"], 300, False),
    ("Table 1 building renders", ["render_buildings.py"], 900, True),
    ("Word Table 1 (with the renders)", ["paper_word_tables.py", "table1"], 120, True),
    ("Figure 2 (viewpoint space)", ["plot_viewpoint_space.py"], 900, True),
    ("Figure 4 (viewpoints and path)", ["plot_qualitative.py"], 900, True),
    ("graphical abstract", ["plot_graphical_abstract.py"], 900, True),
]
SOURCE_DATE = "1794960000"      # 2026-11-18 00:00 UTC, written into PDF and SVG metadata instead of "now"


def run_steps(with_meshes):
    env = dict(os.environ, SOURCE_DATE_EPOCH=SOURCE_DATE, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    logs = REBUILT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    steps = [s for s in STEPS if with_meshes or not s[3]]
    assemble = ["paper_assemble.py"] + ([] if with_meshes else ["--skip-mesh-items"])
    steps.append(("collect the paper's files into rebuilt/paper", assemble, 120, False))
    t_all = time.time()
    for k, (name, cmd, limit, _) in enumerate(steps, 1):
        print(f"[{k}/{len(steps)}] {name} ...", end=" ", flush=True)
        t0 = time.time()
        log = logs / f"{k:02d}_{Path(cmd[0]).stem}.log"
        with open(log, "w", encoding="utf-8") as f:
            try:
                r = subprocess.run([sys.executable, *cmd], cwd=CODE, env=env, stdout=f, stderr=subprocess.STDOUT,
                                   timeout=limit)
            except subprocess.TimeoutExpired:
                sys.exit(f"\nstopped: took longer than {limit} s; see {log}")
        if r.returncode:
            sys.exit(f"\nfailed (exit {r.returncode}); see {log}")
        print(f"done in {time.time() - t0:.0f} s")
    print(f"all steps done in {(time.time() - t_all) / 60:.1f} min\n")


TEXT_SUFFIXES = {".csv", ".md", ".svg", ".json", ".txt"}


def docx_parts(path):
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


def same(a, b):
    if a.suffix == ".docx":
        return docx_parts(a) == docx_parts(b)
    if a.suffix in TEXT_SUFFIXES:     # \r\n on Windows, \n elsewhere; git may convert either
        return a.read_bytes().replace(b"\r\n", b"\n") == b.read_bytes().replace(b"\r\n", b"\n")
    return a.read_bytes() == b.read_bytes()


def check(with_meshes):
    mesh_items = {f"{folder}/{stem}.{e}" for folder, stem, _, exts, needs, _ in MANIFEST if needs for e in exts}
    pairs = [(p, REBUILT / "analysis" / p.name) for p in sorted((ROOT / "results" / "analysis").glob("*.csv"))]
    skipped = 0
    for p in sorted((ROOT / "paper").rglob("*")):
        rel = p.relative_to(ROOT / "paper").as_posix()
        if not p.is_file():
            continue
        if not with_meshes and rel in mesh_items:
            skipped += 1
            continue
        pairs.append((p, REBUILT / "paper" / rel))
    bad = [(p, q) for p, q in pairs if not q.exists() or not same(p, q)]
    print(f"compared {len(pairs)} stored files with their rebuilt copies: "
          f"{len(pairs) - len(bad)} identical, {len(bad)} different")
    if skipped:
        print(f"({skipped} files need the meshes and were not checked; see meshes/README.md)")
    for p, q in bad:
        print("  DIFFERENT:" if q.exists() else "  MISSING:", p.relative_to(ROOT).as_posix())
    return not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-meshes", action="store_true", help="also rebuild the items that need the meshes")
    ap.add_argument("--check-only", action="store_true", help="skip the rebuild; only compare")
    a = ap.parse_args()
    if not a.check_only:
        run_steps(a.with_meshes)
    sys.exit(0 if check(a.with_meshes) else 1)
