"""Tables 1-5 as Word tables, as they appear in the manuscript, and Supplementary Table S1.

Reads the per-run tables of analyse_results.py (rebuilt/analysis/final_runs.csv, ablation_runs.csv)
and the move-recording runs in results/moves/, and writes:

    rebuilt/generated/tables/T2d_stop_corrected_rth05.{csv,md}   Supplementary Table S1: all 24 cells
    rebuilt/generated/tables/T7d / T8d / T9d_ablation_*          Tables 3, 5, 4 as CSV (two decimals)
    rebuilt/generated/word/Table_2_main_results.docx              Table 2
    rebuilt/generated/word/Table_3/4/5_ablation_*.docx            Tables 3-5
    rebuilt/generated/word/Table_1_instances.docx                 Table 1 (python paper_word_tables.py table1;
                                                                  needs the renders of render_buildings.py)

Ablation values are paired by seed: an arm minus its reference at the same building,
target and seed. Path is read on one yardstick, the change against trimmed path-aware
greedy theta = 0.5 at matched coverage.

    python paper_word_tables.py            # Tables 2-5 and S1
    python paper_word_tables.py table1     # Table 1 (after render_buildings.py)

In labels and notes, "θ_{p}" stands for θ with a subscript p (Word subscript; plain "θp" in CSV).
Every sd is the sd over seeds 42/43/44 within one cell. The stop-corrected change is
computed per seed and then averaged, so it has an sd of its own:

    J = path + c * viewpoints        change = 100 * (J_ours / J_baseline - 1)

analyse_results.py's win-rate sweep (T4) instead compares cell means. At c = 10 m the
two differ by at most 0.016 points, with no change of sign in any cell.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import docx
import numpy as np
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

import paths as P

RUNS = P.ANALYSIS
WORD = P.GENERATED / "word"
TABLES = P.GENERATED / "tables"
RENDERS = P.GENERATED / "figures" / "buildings"     # render_buildings.py, the Features column of Table 1

STOP_COST_M = 10.0                  # metres of path per viewpoint
ARM = "rth05"                       # headline: path-aware re-insertion, theta_r = 0.5
SHOWN = ("easy", "mushroom")        # buildings in the manuscript tables; the rest go to the supplement
ORDER = ("easy", "twin", "concave", "inside_out", "elevator", "mushroom")
NAME = {"easy": "Easy", "twin": "Twin towers", "concave": "Concave", "inside_out": "Inside-out",
        "elevator": "Elevator", "mushroom": "Mushroom"}
TARGETS = ("90", "95", "98", "99")
ABLATION_TARGETS = ("90", "98")
# key, change field, viewpoint-count field, label. Path-aware greedy is reported trimmed, (Section 5.2).
BASELINES = (("ss", "ss_adv", "ss_rung", "Single-shell"),
             ("ms", "ms_adv", "ms_rung", "Five-shell"),
             ("pa05", "pa05_trim_adv", "pa05_trim_n", "Path-aware θ = 0.5 (trimmed)"),
             ("pa10", "pa10_trim_adv", "pa10_trim_n", "Path-aware θ = 1.0 (trimmed)"))
# Ablations: every arm is compared with a reference
# run at the same building, target and seed. Path is measured on one yardstick, the
# change against trimmed path-aware greedy theta = 0.5 at matched coverage.
YARDSTICK = "pa05_trim_adv"
OPERATOR_ARMS = (("method", "Both operators, θ_{r} = 0"), ("a1_refine_only", "Refinement only"),
                 ("a1_prune_only_rth05", "Prune-and-reinsert only"), ("a1_init_only", "Random selection only"))
AXIS_ARMS = (("a2_tangential", "Tangential only"), ("a2_normal", "Normal only"))

FONT_NAME, FONT_PT = "Times New Roman", 9
PAGE_CM = 15.92                     # A4 less 2.54 cm margins
GAP_CM = 0.08                       # extra width on the first column of each later building
CELL_MARGIN_TWIPS = 20              # left and right, 0.035 cm; Word's default of 0.19 cm wraps the sds


def mean_sd(values):
    return float(np.mean(values)), float(np.std(values, ddof=1))


def read_runs(name):
    with open(RUNS / name, newline="") as f:
        return list(csv.DictReader(f))


def summarise(rs, c=STOP_COST_M):
    """One cell: coverage, M and, per baseline, the path and stop-corrected change, over its seeds."""
    assert len(rs) == 3, len(rs)
    cell = {"M": int(rs[0]["viewpoints"]),
            "coverage": mean_sd([float(r["coverage_pct"]) for r in rs]),
            "path": mean_sd([float(r["path_m"]) for r in rs])}
    for key, adv, n, _ in BASELINES:
        dpath, dstop = [], []
        for r in rs:
            ours, m = float(r["path_m"]), float(r["viewpoints"])
            a = float(r[adv])
            theirs = ours / (1 + a / 100)
            dpath.append(a)
            dstop.append(100 * ((ours + c * m) / (theirs + c * float(r[n])) - 1))
        cell[key] = {"path": mean_sd(dpath), "stop": mean_sd(dstop)}
    return cell


def load_cells():
    runs = [r for r in read_runs("final_runs.csv") if r["arm"] == ARM]
    return {(b, t): summarise([r for r in runs if r["building"] == b and r["target"] == t])
            for b in ORDER for t in TARGETS}


def load_ablations():
    """ablation_runs.csv by (arm, building, target) -> {seed: run}."""
    by = {}
    for r in read_runs("ablation_runs.csv"):
        by.setdefault((r["arm"], r["building"], r["target"]), {})[r["seed"]] = r
    return by


def seed_runs(by, arm, b, t):
    rs = by[arm, b, t]
    assert len(rs) == 3, (arm, b, t, len(rs))
    return rs


def absolute(by, arm, field, b, t):
    return mean_sd([float(r[field]) for r in seed_runs(by, arm, b, t).values()])


def paired(by, arm, ref, field, b, t):
    """Arm minus reference, same seed."""
    a, r = seed_runs(by, arm, b, t), seed_runs(by, ref, b, t)
    assert a.keys() == r.keys(), (arm, ref, b, t)
    return mean_sd([float(a[s][field]) - float(r[s][field]) for s in a])


def gain_recovered(by, arm, b, t):
    """Coverage gained over the random start as a share of refinement on all axes, per seed."""
    a, full, floor = (seed_runs(by, x, b, t) for x in (arm, "a1_refine_only", "a1_init_only"))
    cov = lambda rs, s: float(rs[s]["coverage_pct"])
    return mean_sd([100 * (cov(a, s) - cov(floor, s)) / (cov(full, s) - cov(floor, s)) for s in a])


def load_moves():
    """Refinement moves of the method (runs with record_moves, results/moves/).
    Totals over every iteration, per seed; prune-and-reinsert relocations are not moves."""
    final = {(r["building"], r["target"], r["seed"]): r for r in read_runs("final_runs.csv") if r["arm"] == ARM}
    out = {}
    for f in sorted((P.RESULTS / "moves").glob("*_rth05_moves_s*.json")):
        b, rest = f.stem.split("_t", 1)
        t, seed = rest.split("_rth05_moves_s")
        r = json.loads(f.read_text())
        ref = final[b, t, seed]             # recording must not change the run
        assert abs(r["coverage_pct"] - float(ref["coverage_pct"])) < 1e-9, f.name
        assert abs(r["path_length_m"] - float(ref["path_m"])) < 1e-9, f.name
        total = {}
        for h in r["history"]:
            for k, v in h["moves"].items():
                total[k] = total.get(k, 0) + v
        out.setdefault((b, t), {})[seed] = {
            "displacement": 100 * total["tangential_sq_m2"] / (total["tangential_sq_m2"] + total["normal_sq_m2"]),
            "proposal": 100 * total["proposal_tangential_var_m2"]
                        / (total["proposal_tangential_var_m2"] + total["proposal_normal_var_m2"]),
            "tangential_clamp": 100 * total["tangential_at_clamp"] / total["viewpoints"],
            "normal_clamp": 100 * total["normal_at_clamp"] / total["viewpoints"]}
    for key in out:
        assert len(out[key]) == 3, key
    return out


def check_against_master(cells):
    """The per-seed route must reproduce final_master.csv, or the inputs have drifted."""
    master = [r for r in read_runs("final_master.csv") if r["arm"] == ARM]
    assert len(master) == len(cells)
    for r in master:
        cell = cells[r["building"], r["target"]]
        assert abs(cell["coverage"][0] - float(r["coverage_mean"])) < 1e-9
        for key, adv, _, _ in BASELINES:
            assert abs(cell[key]["path"][0] - float(r[f"{key}_{adv.split('_', 1)[1]}_mean"])) < 1e-9
            assert abs(cell[key]["path"][1] - float(r[f"{key}_{adv.split('_', 1)[1]}_sd"])) < 1e-9


def check_ablations(by):
    """Reproduce ablation_summary.csv, and the method rows must be the headline runs."""
    for r in read_runs("ablation_summary.csv"):
        if (r["arm"], r["building"], r["target"]) in by:
            b, t = r["building"], r["target"]
            assert abs(absolute(by, r["arm"], "coverage_pct", b, t)[0] - float(r["coverage_mean"])) < 1e-9
            assert abs(absolute(by, r["arm"], YARDSTICK, b, t)[0] - float(r["adv_pa05_trim_mean"])) < 1e-9
    final = {(r["building"], r["target"], r["seed"]): r for r in read_runs("final_runs.csv") if r["arm"] == ARM}
    for (arm, b, t), rs in by.items():
        if arm == "method_rth05":
            for seed, r in rs.items():
                assert r == final[b, t, seed] | {"arm": "method_rth05"}, (b, t, seed)


def pm(value, spec="+.1f", sd_spec=".1f", gap=""):
    """mean±sd with a true minus sign; a mean that rounds to zero carries no sign."""
    m, s = value
    text = format(m, spec)
    if float(text) == 0:
        text = text.lstrip("+-")
    return f"{text.replace('-', '−')}{gap}±{gap}{format(s, sd_spec)}"


SUBSCRIPT = re.compile(r"_\{(.*?)\}")


def flat(text):
    """Label markup as plain text: "θ_{p}" -> "θp"."""
    return SUBSCRIPT.sub(r"\1", str(text))


def add_runs(paragraph, text, size, bold=False, italic=False):
    """Text with "_{x}" written as subscript x."""
    pieces = SUBSCRIPT.split(str(text))      # even indices: normal text, odd: subscripts
    for i, piece in enumerate(pieces):
        if piece:
            run = paragraph.add_run(piece)
            run.bold, run.italic, run.font.size = bold, italic or None, Pt(size)
            run.font.subscript = True if i % 2 else None


def write_all_cells(cells):
    header = ["Building", "Target", "M", "Coverage (%)", "Path (m)"]
    for _, _, _, label in BASELINES:
        header += [f"{label}: Δ path (%)", f"{label}: Δ stop-corrected (%)"]
    rows = []
    for (b, t), cell in cells.items():
        row = [NAME[b], f"{t}%", cell["M"], pm(cell["coverage"], ".2f", ".2f", " "), f"{cell['path'][0]:.0f}"]
        for key, _, _, _ in BASELINES:
            row += [pm(cell[key]["path"], "+.2f", ".2f", " "), pm(cell[key]["stop"], "+.2f", ".2f", " ")]
        rows.append(row)
    write_csv_md("T2d_stop_corrected_rth05", header, rows,
                 f"Mean ± sd over seeds 42/43/44 in each cell. Δ stop-corrected compares path + c × viewpoints with "
                 f"c = {STOP_COST_M:.0f} m, computed per seed. Negative = MANTLE better. Comparator: first rung at or "
                 "above MANTLE's total coverage. Path-aware greedy trimmed; single- and five-shell greedy not.")


def write_csv_md(stem, header, rows, note):
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = ["<!-- generated by code/paper_word_tables.py; do not edit -->", "",
          "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    md += ["", note]
    (TABLES / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"table {stem}: {len(rows)} rows")


# =============================================================================
# Table specs. A spec is what both writers draw:
#   caption, note, stub_cm (label column, measure column)
#   groups  [(heading, [column labels])]         one block of data columns per building
#   rows    ("full", label, values)              label spans both stub columns
#           ("group", label, [(measure, values)]) label spans its measure rows
#           ("panel", heading)                   spans the whole table
#           ("rule",)                            light rule under the row before
#   values  [(text or number, bold)], one per data column
# =============================================================================
def delta(value, digits=1):
    """A change cell: bold when the baseline is better, judged on the printed mean (0.0 is parity)."""
    spec, sd_spec, gap = (("+.1f", ".1f", "") if digits == 1 else ("+.2f", ".2f", " "))
    return pm(value, spec, sd_spec, gap), float(format(value[0], spec)) > 0


def coverage_cell(cell, digits=1):
    return pm(cell["coverage"], ".2f", ".2f", "" if digits == 1 else " "), False


def master_spec(cells):
    def across(get):
        return [get(cells[b, t]) for b in SHOWN for t in TARGETS]

    rows = [("full", "MANTLE coverage (%)", across(coverage_cell)),
            ("full", "MANTLE viewpoints M", across(lambda c: (c["M"], False))),
            ("rule",)]
    for key, _, _, label in BASELINES:
        rows.append(("group", label.replace("θ =", "θ_{p} ="),
                     [("∆ path", across(lambda c: delta(c[key]["path"]))),
                      ("∆ stop", across(lambda c: delta(c[key]["stop"])))]))
    return {"caption": "Table 2: Comparison of MANTLE against the three greedy baselines",
            "note": ("Δ path is the percentage difference in absolute path length of MANTLE against the "
                     "baselines. Δ stop is the percentage final difference in path if a per-viewpoint stopping cost "
                     f"of c = {STOP_COST_M:.0f} m is added to all viewpoints. Negative values indicate MANTLE’s "
                     "path is shorter."),
            "stub_cm": (2.47, 0.93),
            "groups": [(f"{NAME[b]}, observable coverage target (%)", list(TARGETS)) for b in SHOWN],
            "rows": rows}


ABLATION_CELLS = [(b, t) for b in SHOWN for t in ABLATION_TARGETS]
ABLATION_GROUPS = [(f"{NAME[b]}, coverage target (%)", list(ABLATION_TARGETS)) for b in SHOWN]


def plain(value, spec, fine):
    """An ablation cell: no bold; `fine` adds a decimal for the CSV copies."""
    sd_spec = ".2f" if fine else spec[-3:]
    if fine:
        spec = spec[:-2] + "2f"
    return pm(value, spec, sd_spec, " " if fine else ""), False


def across(get):
    return [get(b, t) for b, t in ABLATION_CELLS]


def reference_rows(by, arm, label, fine):
    """The reference arm in absolute terms: coverage, and its path change on the yardstick."""
    return ("group", label, [
        ("Coverage (%)", across(lambda b, t: plain(absolute(by, arm, "coverage_pct", b, t), ".2f", fine))),
        ("Path vs greedy (%)", across(lambda b, t: plain(absolute(by, arm, YARDSTICK, b, t), "+.1f", fine)))])


def delta_rows(by, arm, ref, label, fine):
    """Coverage relative to the reference arm; path matched against greedy at the arm's OWN coverage."""
    return ("group", label, [
        ("Δ coverage", across(lambda b, t: plain(paired(by, arm, ref, "coverage_pct", b, t), "+.2f", fine))),
        ("Path vs greedy (%)", across(lambda b, t: plain(absolute(by, arm, YARDSTICK, b, t), "+.1f", fine)))])


PATH_NOTE = ("Path vs greedy is the percentage difference in path length of the {what} against path-aware "
             "greedy (θ_{{p}} = 0.5; trimmed) at matched coverage{of}. Δ coverage is measured against MANTLE. "
             "Negative values indicate lower coverage and shorter paths.")


def operators_spec(by, fine=False):
    rows = [reference_rows(by, "method_rth05", "MANTLE", fine), ("rule",)]
    rows += [delta_rows(by, arm, "method_rth05", label, fine) for arm, label in OPERATOR_ARMS]
    return {"caption": "Table 3: Per-component ablations for local refinement and prune-and-reinsert",
            "note": PATH_NOTE.format(what="component", of=" of the component"),
            "stub_cm": (2.4, 2.6), "groups": ABLATION_GROUPS, "rows": rows}


def viewpoint_space_spec(by, ref="method_rth05", arm="a4_constructed_rth05", fine=False):
    rows = [reference_rows(by, ref, "MANTLE", fine), ("rule",),
            delta_rows(by, arm, ref, "Candidate-free", fine)]
    return {"caption": "Table 5: MANTLE with and without a viewpoint space",
            "note": PATH_NOTE.format(what="arm", of=""),
            "stub_cm": (2.4, 2.6), "groups": ABLATION_GROUPS, "rows": rows}


def axes_spec(by, moves, fine=False):
    def moved(field):
        return across(lambda b, t: plain(mean_sd([s[field] for s in moves[b, t].values()]), ".1f", fine))

    def recovered(arm):
        return across(lambda b, t: plain(gain_recovered(by, arm, b, t), ".1f", fine))

    rows = [("panel", "(a) Refinement moves of MANTLE"),
            ("full", "Tangential share of displacement (%)", moved("displacement")),
            ("full", "Tangential share of proposal variance (%)", moved("proposal")),
            ("full", "Tangential σ at the clamp (% of viewpoints)", moved("tangential_clamp")),
            ("full", "Normal σ at the clamp (% of viewpoints)", moved("normal_clamp")),
            ("rule",),
            ("panel", "(b) Refinement confined to one subspace (prune-and-reinsert off)"),
            ("group", "All axes", [("Coverage (%)", across(
                lambda b, t: plain(absolute(by, "a1_refine_only", "coverage_pct", b, t), ".2f", fine)))])]
    for arm, label in AXIS_ARMS:
        rows.append(("group", label, [
            ("∆ coverage", across(lambda b, t: plain(paired(by, arm, "a1_refine_only", "coverage_pct", b, t),
                                                     "+.2f", fine))),
            ("Gain recovered (%)", recovered(arm))]))
    return {"caption": "Table 4: Ablations for geometry-adaptive search: (a) shape of proposal distribution and "
                       "share of displacement; (b) results for motion constrained in one direction",
            "note": "Negative values indicate lower coverage than the all axes baseline.",
            "stub_cm": (2.4, 3.6), "groups": ABLATION_GROUPS, "rows": rows}


def spec_csv(stem, spec):
    header = ["Row", "Measure"] + [f"{g.split(',')[0]} {c}%" for g, cols in spec["groups"] for c in cols]
    rows, panel = [], ""
    for entry in spec["rows"]:
        prefix = f"{panel}: " if panel else ""
        if entry[0] == "panel":
            panel = entry[1]
        elif entry[0] == "full":
            rows.append([flat(prefix + entry[1]), ""] + [v for v, _ in entry[2]])
        elif entry[0] == "group":
            rows += [[flat(prefix + entry[1]), flat(measure)] + [v for v, _ in values] for measure, values in entry[2]]
    write_csv_md(stem, header, rows, flat(spec["note"]))


def column_widths(spec):
    a, b = spec["stub_cm"]
    n = sum(len(cols) for _, cols in spec["groups"])
    data = (PAGE_CM - a - b - GAP_CM * (len(spec["groups"]) - 1)) / n
    widths = [a, b]
    for i, (_, cols) in enumerate(spec["groups"]):
        widths += [data + (GAP_CM if i else 0)] + [data] * (len(cols) - 1)
    return widths


def group_starts(spec, first):
    starts, col = [], first
    for _, cols in spec["groups"]:
        starts.append(col)
        col += len(cols)
    return starts


def row_count(entry):
    return len(entry[2]) if entry[0] == "group" else 0 if entry[0] == "rule" else 1


# Later siblings of tcBorders and noWrap in a tcPr; Word expects the schema order.
AFTER_BORDERS = ("w:shd", "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark")
AFTER_NOWRAP = AFTER_BORDERS[2:]
RULE_HEAVY, RULE_LIGHT = 8, 4           # eighths of a point


def new_document():
    """An A4 page with 2.54 cm margins, Times New Roman at the table size."""
    doc = docx.Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Cm(2.54)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = FONT_NAME, Pt(FONT_PT)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_NAME)
    normal.paragraph_format.space_before = normal.paragraph_format.space_after = Pt(0)
    return doc


def add_block(doc, text, size, bold=False):
    paragraph = doc.add_paragraph()
    add_runs(paragraph, text, size, bold)
    return paragraph


def add_caption(doc, text):
    caption = add_block(doc, text, 10, bold=True)
    caption.paragraph_format.space_after = Pt(3)
    caption.paragraph_format.keep_with_next = True


def write_docx(spec, target):
    doc = new_document()
    add_caption(doc, spec["caption"])

    widths = column_widths(spec)
    ncols = len(widths)
    nrows = 2 + sum(row_count(e) for e in spec["rows"])
    t = doc.add_table(rows=nrows, cols=ncols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tbl_pr = t._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(round(PAGE_CM / 2.54 * 1440)))
    margins = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        m = OxmlElement(f"w:{side}")
        m.set(qn("w:w"), str(CELL_MARGIN_TWIPS))
        m.set(qn("w:type"), "dxa")
        margins.append(m)
    tbl_pr.insert_element_before(margins, "w:tblLook")
    for j, cm in enumerate(widths):
        t.columns[j].width = Cm(cm)
        for c in t.columns[j].cells:
            c.width = Cm(cm)

    borders = {}                        # one tcBorders per merged cell

    def rule(row, size, edge="bottom", cols=None):
        # A full-width rule walks the row itself: t.cell() would return the top of a vertical merge.
        tcs = t.rows[row]._tr.tc_lst if cols is None else [t.cell(row, col)._tc for col in cols]
        for tc in tcs:
            borders.setdefault(id(tc), (tc, {}))[1][edge] = size

    def put(cell, value, bold=False, align=WD_ALIGN_PARAGRAPH.RIGHT, nowrap=True, italic=False):
        paragraph = cell.paragraphs[0]
        paragraph.alignment = align
        add_runs(paragraph, value, FONT_PT, bold, italic)
        if nowrap:
            cell._tc.get_or_add_tcPr().insert_element_before(OxmlElement("w:noWrap"), *AFTER_NOWRAP)

    def data(row, values):
        for j, (value, bold) in enumerate(values):
            put(t.cell(row, 2 + j), value, bold)

    left = WD_ALIGN_PARAGRAPH.LEFT
    for (heading, cols), col in zip(spec["groups"], group_starts(spec, 2)):
        put(t.cell(0, col).merge(t.cell(0, col + len(cols) - 1)), heading, True, WD_ALIGN_PARAGRAPH.CENTER)
        rule(0, RULE_LIGHT, cols=range(col, col + len(cols)))
        for j, label in enumerate(cols):
            put(t.cell(1, col + j), label, True)
    rule(0, RULE_HEAVY, "top")
    rule(1, RULE_LIGHT)

    row = 2
    for entry in spec["rows"]:
        kind = entry[0]
        if kind == "rule":
            rule(row - 1, RULE_LIGHT)
        elif kind == "panel":
            put(t.cell(row, 0).merge(t.cell(row, ncols - 1)), entry[1], align=left, nowrap=False, italic=True)
        elif kind == "full":
            put(t.cell(row, 0).merge(t.cell(row, 1)), entry[1], align=left)
            data(row, entry[2])
        else:
            _, label, measures = entry
            put(t.cell(row, 0).merge(t.cell(row + len(measures) - 1, 0)), label, align=left, nowrap=False)
            for i, (measure, values) in enumerate(measures):
                put(t.cell(row + i, 1), measure, align=left)
                data(row + i, values)
        row += row_count(entry)
    rule(row - 1, RULE_HEAVY)

    for tc, edges in borders.values():
        element = OxmlElement("w:tcBorders")
        for edge in ("top", "bottom"):      # schema order
            if edge in edges:
                e = OxmlElement(f"w:{edge}")
                e.set(qn("w:val"), "single")
                e.set(qn("w:sz"), str(edges[edge]))
                e.set(qn("w:space"), "0")
                e.set(qn("w:color"), "000000")
                element.append(e)
        tc.get_or_add_tcPr().insert_element_before(element, *AFTER_BORDERS)

    for i, r in enumerate(t.rows):          # the table never splits across pages
        for c in r.cells:
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            for paragraph in c.paragraphs:
                paragraph.paragraph_format.keep_with_next = i < nrows - 1

    add_block(doc, spec["note"], 8).paragraph_format.space_before = Pt(3)
    doc.save(target)
    print(f"wrote {target}")


# Table 1: the manuscript's layout. Rows from paper_tables.py (T1_instances.csv); the Features
# column holds each building's render (render_buildings.py), at the manuscript's size.
TABLE1_WIDTHS_TWIPS = (1600, 1500, 2500, 1600, 1826)
TABLE1_IMAGE_CM = (1.517, 2.0)
TABLE1_NOTE = ('The six building models are taken from the "Skyscrapers pack" by assetfactory on Sketchfab '
               "(Free Standard licence, accessed August 2025).")


def element(tag, **attributes):
    """A Word XML element, e.g. element("w:tcW", w=1600, type="dxa")."""
    e = OxmlElement(tag)
    for name, value in attributes.items():
        e.set(qn(f"w:{name}"), str(value))
    return e


def table1_cell(cell, width, edges, align):
    """Width, horizontal rules and paragraph layout of one cell of Table 1."""
    properties = cell._tc.get_or_add_tcPr()
    for child in list(properties):
        properties.remove(child)
    properties.append(element("w:tcW", w=width, type="dxa"))
    if edges:
        borders = element("w:tcBorders")
        for edge, size in edges:
            borders.append(element(f"w:{edge}", val="single", sz=size, space=0, color="000000"))
        properties.append(borders)
    properties.append(element("w:vAlign", val="center"))
    layout = cell.paragraphs[0]._p.get_or_add_pPr()
    for child in list(layout):
        layout.remove(child)
    layout.append(element("w:keepNext"))
    layout.append(element("w:spacing", before=40, after=40, line=240, lineRule="auto"))
    layout.append(element("w:jc", val=align))


def write_table1(target):
    """Table 1 with the building pictures: horizontal rules only, as in Tables 2-5."""
    with open(TABLES / "T1_instances.csv", newline="", encoding="utf-8") as f:
        header, *rows = list(csv.reader(f))
    doc = new_document()
    add_caption(doc, "Table 1: Building instances used for evaluation")
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    properties = t._tbl.tblPr
    for child in list(properties):
        properties.remove(child)
    properties.append(element("w:tblW", w=sum(TABLE1_WIDTHS_TWIPS), type="dxa"))
    properties.append(element("w:jc", val="center"))
    properties.append(element("w:tblLayout", type="fixed"))
    properties.append(element("w:tblLook", val="04A0"))
    for column, width in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), TABLE1_WIDTHS_TWIPS):
        column.set(qn("w:w"), str(width))
    features = header.index("Features")
    for i, row in enumerate([header, *rows]):
        row_properties = element("w:trPr")
        row_properties.append(element("w:cantSplit"))
        t.rows[i]._tr.insert(0, row_properties)
        edges = [("top", 8), ("bottom", 4)] if i == 0 else [("bottom", 8)] if i == len(rows) else []
        for j, value in enumerate(row):
            cell = t.cell(i, j)
            table1_cell(cell, TABLE1_WIDTHS_TWIPS[j], edges, "left" if j == 0 else "center")
            if i and j == features:
                cell.paragraphs[0].add_run().add_picture(str(RENDERS / Path(value).name), width=Cm(TABLE1_IMAGE_CM[0]),
                                                         height=Cm(TABLE1_IMAGE_CM[1]))
            else:
                add_runs(cell.paragraphs[0], value, FONT_PT, bold=i == 0)
    add_block(doc, TABLE1_NOTE, 8).paragraph_format.space_before = Pt(3)
    doc.save(target)
    print(f"wrote {target}")


def main():
    cells = load_cells()
    check_against_master(cells)
    by = load_ablations()
    check_ablations(by)
    moves = load_moves()
    write_all_cells(cells)
    spec_csv("T7d_ablation_operators", operators_spec(by, fine=True))
    spec_csv("T9d_ablation_viewpoint_space", viewpoint_space_spec(by, fine=True))
    spec_csv("T8d_ablation_axes", axes_spec(by, moves, fine=True))
    WORD.mkdir(parents=True, exist_ok=True)
    for spec, stem in ((master_spec(cells), "Table_2_main_results"),
                       (operators_spec(by), "Table_3_ablation_operators"),
                       (viewpoint_space_spec(by), "Table_5_ablation_viewpoint_space"),
                       (axes_spec(by, moves), "Table_4_ablation_refinement_axes")):
        write_docx(spec, WORD / f"{stem}.docx")


if __name__ == "__main__":
    if sys.argv[1:] == ["table1"]:
        WORD.mkdir(parents=True, exist_ok=True)
        write_table1(WORD / "Table_1_instances.docx")
    else:
        main()
