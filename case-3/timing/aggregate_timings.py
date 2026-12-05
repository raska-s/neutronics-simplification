"""
aggregate_timings.py

Read the per-run JSON files written by cubit_timing_runner.py and produce:

  * timings_per_run.csv    -- one row per (label, rep), phase totals as columns
  * timings_summary.csv    -- one row per label, median and spread across reps
  * timings_table.tex      -- a LaTeX table in the style of the paper's other
                              Case 3 tables, ready to paste in
  * repair_counts.csv      -- how many manual repair commands each journal needed

Usage:

    python aggregate_timings.py --results results --out report --keep-warmup

The median over repeats is reported. Without --keep-warmup the first repeat
of each geometry is discarded. The "common" total covers the steps every
geometry goes through; the "as-run" total adds the case-specific repair
commands.
"""

import argparse
import csv
import glob
import json
import os
import statistics
from collections import defaultdict


# Order phases appear in the report. Anything not listed is appended at the end.
PHASE_ORDER = [
    "import_heal",
    "transform",
    "imprint",
    "merge",
    "webcut",
    "blocks",
    "mesh_setup",
    "mesh",
    "export",
    "repair_geom",
    "repair_mesh",
    "config",
    "unclassified",
]

# Phases shown as columns in the LaTeX table
TEX_PHASES = ["import_heal", "imprint", "merge", "webcut", "mesh", "export"]

TEX_PHASE_LABELS = {
    "import_heal": "Import/heal",
    "imprint": "Imprint",
    "merge": "Merge",
    "webcut": "Webcut",
    "mesh": "Mesh",
    "export": "Export",
}


def load_runs(results_dir, keep_warmup=False):
    runs = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*_rep*.json"))):
        with open(path, "r", encoding="utf-8") as fh:
            r = json.load(fh)
        if not keep_warmup and r.get("rep") == 1:
            continue
        runs.append(r)
    return runs


def phase_totals(run):
    """Return {phase: seconds}, plus common/repair/as-run totals."""
    by_phase = defaultdict(float)
    common = 0.0
    repair = 0.0
    for c in run["commands"]:
        by_phase[c["phase"]] += c["seconds"]
        if c["kind"] == "common":
            common += c["seconds"]
        elif c["kind"] == "repair":
            repair += c["seconds"]
    return dict(by_phase), common, repair


def repair_command_count(run):
    return sum(1 for c in run["commands"] if c["kind"] == "repair")


def tex_label(p):
    """Row label for the LaTeX table: 'Base', '$p=1$', '$p=10^{-2}$'."""
    if p is None:
        return "Base"
    exponent = p.split("e")[1]
    if exponent in ("0", "+0"):
        return "$p=1$"
    return "$p=10^{%s}$" % exponent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-warmup", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    runs = load_runs(args.results, args.keep_warmup)
    if not runs:
        raise SystemExit("no run JSON found in %s (all warm-ups?)" % args.results)

    manifest_path = os.path.join(args.results, "manifest.json")
    order = []
    p_of = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as fh:
            man = json.load(fh)
        for g in man["geometries"]:
            order.append(g["label"])
            p_of[g["label"]] = g.get("p")
    else:
        order = sorted({r["label"] for r in runs})

    # ---- discover phases actually present -------------------------------
    seen = set()
    for r in runs:
        pt, _, _ = phase_totals(r)
        seen.update(pt)
    phases = [p for p in PHASE_ORDER if p in seen]
    phases += sorted(seen - set(phases))

    # ---- per-run CSV -----------------------------------------------------
    per_run_path = os.path.join(args.out, "timings_per_run.csv")
    with open(per_run_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "rep", "wall_s", "common_s", "repair_s",
                    "repair_cmds", "volumes", "surfaces", "tris",
                    "cubit_errors"] + ["%s_s" % p for p in phases])
        for r in sorted(runs, key=lambda x: (order.index(x["label"])
                                             if x["label"] in order else 99,
                                             x["rep"])):
            pt, common, repair = phase_totals(r)
            m = r.get("metrics", {})
            w.writerow([
                r["label"], r["rep"], "%.3f" % r["wall_seconds"],
                "%.3f" % common, "%.3f" % repair, repair_command_count(r),
                m.get("volumes"), m.get("surfaces"), m.get("tris"),
                sum(c["cubit_errors"] for c in r["commands"]),
            ] + ["%.3f" % pt.get(p, 0.0) for p in phases])

    # ---- group by label --------------------------------------------------
    grouped = defaultdict(list)
    for r in runs:
        grouped[r["label"]].append(r)

    summary = {}
    for label, rs in grouped.items():
        agg = {"n": len(rs), "p": p_of.get(label)}
        commons, repairs, walls = [], [], []
        per_phase = defaultdict(list)
        for r in rs:
            pt, common, repair = phase_totals(r)
            commons.append(common)
            repairs.append(repair)
            walls.append(r["wall_seconds"])
            for p in phases:
                per_phase[p].append(pt.get(p, 0.0))
        agg["common_median"] = statistics.median(commons)
        agg["repair_median"] = statistics.median(repairs)
        agg["asrun_median"] = statistics.median(
            [c + rp for c, rp in zip(commons, repairs)])
        agg["wall_median"] = statistics.median(walls)
        agg["wall_min"] = min(walls)
        agg["wall_max"] = max(walls)
        agg["wall_spread_pct"] = (
            100.0 * (max(walls) - min(walls)) / statistics.median(walls)
            if statistics.median(walls) else 0.0)
        agg["phase_median"] = {p: statistics.median(per_phase[p]) for p in phases}
        agg["repair_cmds"] = repair_command_count(rs[0])
        m = rs[0].get("metrics", {})
        agg["volumes"] = m.get("volumes")
        agg["surfaces"] = m.get("surfaces")
        agg["tris"] = m.get("tris")
        summary[label] = agg

    labels = [l for l in order if l in summary]
    labels += [l for l in sorted(summary) if l not in labels]

    # ---- summary CSV -----------------------------------------------------
    summary_path = os.path.join(args.out, "timings_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "p", "n_reps", "common_median_s",
                    "repair_median_s", "asrun_median_s", "wall_median_s",
                    "wall_spread_pct", "repair_cmds", "volumes", "surfaces",
                    "tris"] + ["%s_median_s" % p for p in phases])
        for label in labels:
            a = summary[label]
            w.writerow([
                label, a["p"], a["n"],
                "%.2f" % a["common_median"], "%.2f" % a["repair_median"],
                "%.2f" % a["asrun_median"], "%.2f" % a["wall_median"],
                "%.1f" % a["wall_spread_pct"], a["repair_cmds"],
                a["volumes"], a["surfaces"], a["tris"],
            ] + ["%.2f" % a["phase_median"][p] for p in phases])

    # ---- repair counts ---------------------------------------------------
    repair_path = os.path.join(args.out, "repair_counts.csv")
    with open(repair_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "p", "repair_cmds", "repair_median_s", "commands"])
        for label in labels:
            rs = grouped[label][0]
            cmds = [c["command"] for c in rs["commands"] if c["kind"] == "repair"]
            w.writerow([label, summary[label]["p"], len(cmds),
                        "%.2f" % summary[label]["repair_median"],
                        " | ".join(cmds)])

    # ---- LaTeX table -----------------------------------------------------
    tex_phases = [p for p in TEX_PHASES if p in phases]
    ncol = len(tex_phases) + 2
    lines = []
    lines.append("% Generated by aggregate_timings.py -- check before use.")
    lines.append("%% Times are medians over %d timed repeats, warm-up discarded."
                 % max(a["n"] for a in summary.values()))
    lines.append("\\begin{table}[width=1\\linewidth,cols=%d,pos=h]" % (ncol + 1))
    lines.append("\\caption{Geometry preparation time for the Case 3 geometries, "
                 "by pipeline stage. Times are medians over repeated runs on a "
                 "single machine, with the case-specific repair commands "
                 "excluded so that every geometry passes through an identical "
                 "pipeline. The as-run column adds those repair commands back. "
                 "Stage columns do not sum to the common total, which also "
                 "includes minor stages omitted here.}"
                 "\\label{tbl:case3_prep_time}")
    lines.append("\\centering")
    lines.append("\\footnotesize")
    lines.append("\\begin{tabular}{l%s}" % ("c" * (len(tex_phases) + 2)))
    lines.append("\\toprule")
    header = [" "] + [TEX_PHASE_LABELS.get(p, p) for p in tex_phases] \
        + ["Common", "As-run"]
    lines.append(" & ".join(header) + " \\\\")
    unit = "\\multicolumn{%d}{c}{Time [min]}" % (len(tex_phases) + 2)
    lines.append(" & " + unit + " \\\\")
    lines.append("\\midrule")
    for label in labels:
        a = summary[label]
        row = [tex_label(a["p"])]
        for p in tex_phases:
            row.append("%.1f" % (a["phase_median"][p] / 60.0))
        row.append("%.1f" % (a["common_median"] / 60.0))
        row.append("%.1f" % (a["asrun_median"] / 60.0))
        lines.append(" & ".join(row) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    tex_path = os.path.join(args.out, "timings_table.tex")
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # ---- console summary -------------------------------------------------
    print("\n%-9s %8s %8s %8s %6s %8s %8s %10s"
          % ("label", "common", "repair", "as-run", "rep#", "spread", "volumes", "tris"))
    print("-" * 78)
    for label in labels:
        a = summary[label]
        print("%-9s %7.1fm %7.1fm %7.1fm %6d %7.1f%% %8s %10s"
              % (label, a["common_median"] / 60, a["repair_median"] / 60,
                 a["asrun_median"] / 60, a["repair_cmds"],
                 a["wall_spread_pct"], a["volumes"], a["tris"]))

    worst = max(summary.values(), key=lambda a: a["wall_spread_pct"])
    if worst["wall_spread_pct"] > 10:
        print("\nWarning: run-to-run spread reaches %.0f%%. Add repeats or "
              "check for background load before quoting these numbers."
              % worst["wall_spread_pct"])

    print("\nWrote:\n  %s\n  %s\n  %s\n  %s"
          % (per_run_path, summary_path, repair_path, tex_path))


if __name__ == "__main__":
    main()
