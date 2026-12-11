"""Shared figure style (Elsevier artwork rules) for every figure of the paper.

Sizes follow Elsevier's column widths: 90 mm single, 140 mm 1.5-column, 190 mm double.
Fonts are Arial and are embedded as TrueType (type 42), which production systems accept.
save() writes a working copy (PDF, SVG, 600 dpi PNG) and, with final=True, the submission
copy (vector PDF plus 1000 dpi RGB TIFF and PNG) to FINAL_DIR.
"""
import paths
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1.0 / 25.4

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "moving-viewpoints",   # fixed SVG element ids, so SVG files are byte-stable
    # math text (bold v, subscripts, primes) in Arial too: Elsevier lists Arial/Helvetica, Times,
    # Courier and Symbol; the matplotlib default would embed DejaVu and Computer Modern.
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    # Pinned explicitly so that a figure's look does not depend on import order.
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}

# Thin dotted reference line (limits, thresholds).
GUIDE = dict(color="#000000", linestyle=":", linewidth=0.7)


def apply():
    plt.rcParams.update(RC)


def tidy(ax):
    """Minimal chrome: drop the top and right spines, ticks point outward."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", pad=2)


def save(fig, out_dir, stem, final=False):
    """Vector (PDF + SVG) plus 600 dpi raster, all from one figure object.

    final=True also writes the submission set to FINAL_DIR (Elsevier artwork rules: vector PDF,
    plus 1000 dpi RGB TIFF and PNG with no transparency, since line art needs 1000 dpi). The
    figure is saved at its own size, not cropped, so its width stays the Elsevier column
    width it was built at (WIDTH_SINGLE / WIDTH_ONEHALF / WIDTH_DOUBLE)."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, stem)
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 600})):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    if final:
        os.makedirs(FINAL_DIR, exist_ok=True)
        fpath = os.path.join(FINAL_DIR, stem)
        fig.savefig(f"{fpath}.pdf")
        for ext, kw in (("png", {}), ("tif", {"pil_kwargs": {"compression": "tiff_lzw"}})):
            fig.savefig(f"{fpath}.{ext}", dpi=1000, **kw)
            from PIL import Image
            with Image.open(f"{fpath}.{ext}") as im:
                rgb = im.convert("RGB")
            rgb.save(f"{fpath}.{ext}", dpi=(1000, 1000), **({"compression": "tiff_lzw"} if ext == "tif" else {}))
    plt.close(fig)
    return path


# Elsevier column widths (artwork-sizing page): 90 mm single, 140 mm 1.5-column, 190 mm double.
WIDTH_SINGLE, WIDTH_ONEHALF, WIDTH_DOUBLE = 90 * MM, 140 * MM, 190 * MM
FINAL_DIR = str(paths.GENERATED / "final")          # the figures that go into the paper
