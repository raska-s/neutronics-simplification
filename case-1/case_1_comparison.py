"""
case_1_comparison.py
=====================
Case 1 (Kobayashi Problem 3), step 4: compare cut against base.

Two modes, selected by --by_energy (must match the mode
case_1_validation.py was run in):

Default: for each position and threshold, compares the forward flux at the
detector (total and per group) between the base and cut geometries.

--by_energy: the same for the per-group cuts, reporting the target group
alongside the total and the other groups.

Output:
  * comparison_summary.csv/.json (total mode) or
    comparison_summary_energy.csv/.json (energy mode)
  * comparison_total_error.png (total mode): bar chart of total-flux
    relative error, grouped by position, one bar per threshold
  * comparison_group_error_g<N>.png x4 (energy mode): bar chart of the
    TARGET group's relative error, grouped by position, one bar per
    threshold, one plot per group

Usage:
    python case_1_comparison.py --method_outdir results_case1 \\
        --validation_outdir results_case1_validation --outdir results_case1_comparison
    python case_1_comparison.py --by_energy
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import openmc

import kobayashi_common as kc


def parse_args():
    p = argparse.ArgumentParser(
        description="Case 1 (Kobayashi) — baseline vs cut detector-flux comparison",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--method_outdir", type=str, default="results_case1",
                   help="Output dir from case_1_method.py (base forward statepoint)")
    p.add_argument("--cutting_outdir", type=str, default=None,
                   help="Output dir from case1_cutting.py (bboxes, for volume "
                        "reduction reporting). Default: results_case1_cutting, "
                        "or results_case1_cutting_energy if --by_energy")
    p.add_argument("--validation_outdir", type=str, default=None,
                   help="Output dir from case_1_validation.py. Default: "
                        "results_case1_validation, or "
                        "results_case1_validation_energy if --by_energy")
    p.add_argument("--outdir", type=str, default=None,
                   help="Default: results_case1_comparison, or "
                        "results_case1_comparison_energy if --by_energy")
    p.add_argument("--by_energy", action="store_true", default=False,
                   help="Energy-resolved mode: compare the 48 per-group "
                        "cut results instead of the default 12 "
                        "total-field ones")
    p.add_argument("--highlight_position", type=int, nargs=2, default=[95, 35],
                   metavar=("X", "Y"),
                   help="--by_energy only: detector position for the "
                        "group_flux_bbox_grid_<pos>_<thr>.png figure")
    p.add_argument("--highlight_threshold", type=float, default=10.0,
                   help="--by_energy only: threshold (%%) used for the "
                        "group_flux_bbox_grid figure")
    args = p.parse_args()
    if args.cutting_outdir is None:
        args.cutting_outdir = "results_case1_cutting_energy" if args.by_energy \
            else "results_case1_cutting"
    if args.validation_outdir is None:
        args.validation_outdir = "results_case1_validation_energy" if args.by_energy \
            else "results_case1_validation"
    if args.outdir is None:
        args.outdir = "results_case1_comparison_energy" if args.by_energy \
            else "results_case1_comparison"
    return args


def find_statepoint(directory):
    matches = sorted(glob.glob(os.path.join(directory, "statepoint.*.h5")))
    if not matches:
        raise FileNotFoundError(f"No statepoint found in {directory}")
    return matches[-1]


def load_cut_params(cutting_outdir, by_energy):
    """Load the bboxes written by case1_cutting.py, for volume change."""
    fname = "cut_geometry_params_energy.json" if by_energy else "cut_geometry_params.json"
    json_path = os.path.join(cutting_outdir, fname)
    with open(json_path) as f:
        return json.load(f)


def get_sim_runtime(sp_path):
    """Simulation-phase runtime (seconds) from a statepoint's runtime dict."""
    with openmc.StatePoint(sp_path) as sp:
        return sp.runtime["simulation"]


def group_values_at_position(flux_by_group, position):
    return {g: kc.flux_at_position(flux_by_group[g], position)
            for g in range(1, kc.N_GROUPS + 1)}


def rel_error_pct(cut, baseline):
    if baseline == 0:
        return float('nan')
    return 100.0 * (cut - baseline) / baseline


def ce_ratio(cut, baseline):
    if baseline == 0:
        return float('nan')
    return cut / baseline


def sig_sigma(a, sigma_a, b, sigma_b):
    """
    Significance of the difference between two independent measurements,
    in units of combined standard deviation: |a-b| / sqrt(sigma_a^2 +
    sigma_b^2). Same formula case_3_comparison.py uses for its baseline-
    vs-cut significance check. A value well below 1 means the two are
    statistically indistinguishable given their reported uncertainties;
    a value of several sigma or more means the difference is unlikely to
    be noise.
    """
    combined = (sigma_a**2 + sigma_b**2) ** 0.5
    if combined == 0:
        return float('nan')
    return abs(a - b) / combined


def _common_row_fields(position, flux_fwd_by_group, flux_fwd_total,
                        flux_cut_by_group, flux_cut_total):
    """baseline/cut/error/C-E for total flux + every individual group,
    at this position — shared by both modes."""
    baseline_total = kc.flux_at_position(flux_fwd_total, position)
    cut_total = kc.flux_at_position(flux_cut_total, position)
    baseline_group = group_values_at_position(flux_fwd_by_group, position)
    cut_group = group_values_at_position(flux_cut_by_group, position)

    row = {
        "baseline_total": baseline_total,
        "cut_total": cut_total,
        "rel_error_total_pct": rel_error_pct(cut_total, baseline_total),
        "ce_ratio_total": ce_ratio(cut_total, baseline_total),
    }
    for g in range(1, kc.N_GROUPS + 1):
        row[f"baseline_g{g}"] = baseline_group[g]
        row[f"cut_g{g}"] = cut_group[g]
        row[f"rel_error_g{g}_pct"] = rel_error_pct(cut_group[g], baseline_group[g])
        row[f"ce_ratio_g{g}"] = ce_ratio(cut_group[g], baseline_group[g])
    return row


def compare_case_total(position, pct, flux_fwd_by_group, flux_fwd_total,
                        std_fwd_by_group, std_fwd_total,
                        validation_outdir, baseline_runtime_sim, cut_params):
    pos_tag = kc.pos_tag(position)
    thr_tag = kc.pct_tag(pct)
    run_dir = os.path.join(validation_outdir, pos_tag, thr_tag)

    sp_cut = find_statepoint(run_dir)
    _, mesh = kc.make_tally()
    flux_cut_by_group, flux_cut_total, std_cut_by_group, std_cut_total = \
        kc.extract_flux_with_std(sp_cut, mesh)
    cut_runtime_sim = get_sim_runtime(sp_cut)

    bbox = cut_params[pos_tag]["thresholds"][f"{pct:g}"]["bbox"]
    retained_volume = kc.retained_solid_volume(bbox)

    row = {
        "position_x": position[0],
        "position_y": position[1],
        "threshold_pct": pct,
    }
    row.update(_common_row_fields(position, flux_fwd_by_group, flux_fwd_total,
                                   flux_cut_by_group, flux_cut_total))

    # --- statistical significance of baseline vs cut, total + per group ---
    baseline_std_total = kc.std_at_position(std_fwd_total, position)
    cut_std_total = kc.std_at_position(std_cut_total, position)
    row["baseline_std_total"] = baseline_std_total
    row["cut_std_total"] = cut_std_total
    row["significance_sigma_total"] = sig_sigma(
        row["baseline_total"], baseline_std_total,
        row["cut_total"], cut_std_total)
    for g in range(1, kc.N_GROUPS + 1):
        b_std = kc.std_at_position(std_fwd_by_group[g], position)
        c_std = kc.std_at_position(std_cut_by_group[g], position)
        row[f"baseline_std_g{g}"] = b_std
        row[f"cut_std_g{g}"] = c_std
        row[f"significance_sigma_g{g}"] = sig_sigma(
            row[f"baseline_g{g}"], b_std, row[f"cut_g{g}"], c_std)
    # --- end significance block ---

    row["baseline_runtime_sim"] = baseline_runtime_sim
    row["cut_runtime_sim"] = cut_runtime_sim
    row["runtime_speedup"] = (baseline_runtime_sim / cut_runtime_sim
                              if cut_runtime_sim else float('nan'))
    row["original_solid_volume"] = kc.ORIGINAL_SOLID_VOLUME
    row["retained_solid_volume"] = retained_volume
    row["volume_reduction_pct"] = (100.0 * (1.0 - retained_volume / kc.ORIGINAL_SOLID_VOLUME))
    return row


def compare_case_energy(position, group, pct, flux_fwd_by_group, flux_fwd_total,
                         validation_outdir, baseline_runtime_sim, cut_params):
    pos_tag = kc.pos_tag(position)
    thr_tag = kc.pct_tag(pct)
    run_dir = os.path.join(validation_outdir, pos_tag, kc.group_tag(group), thr_tag)

    sp_cut = find_statepoint(run_dir)
    _, mesh = kc.make_tally()
    flux_cut_by_group, flux_cut_total = kc.extract_flux(sp_cut, mesh)
    cut_runtime_sim = get_sim_runtime(sp_cut)

    bbox = cut_params[pos_tag]["groups"][str(group)]["thresholds"][f"{pct:g}"]["bbox"]
    retained_volume = kc.retained_solid_volume(bbox)

    row = {
        "position_x": position[0],
        "position_y": position[1],
        "target_group": group,
        "threshold_pct": pct,
    }
    common = _common_row_fields(position, flux_fwd_by_group, flux_fwd_total,
                                 flux_cut_by_group, flux_cut_total)
    row.update(common)
    row["baseline_runtime_sim"] = baseline_runtime_sim
    row["cut_runtime_sim"] = cut_runtime_sim
    row["runtime_speedup"] = (baseline_runtime_sim / cut_runtime_sim
                              if cut_runtime_sim else float('nan'))
    row["original_solid_volume"] = kc.ORIGINAL_SOLID_VOLUME
    row["retained_solid_volume"] = retained_volume
    row["volume_reduction_pct"] = (100.0 * (1.0 - retained_volume / kc.ORIGINAL_SOLID_VOLUME))
    # Convenience aliases for the group the cut was actually optimized for
    row["target_group_baseline"] = common[f"baseline_g{group}"]
    row["target_group_cut"] = common[f"cut_g{group}"]
    row["target_group_rel_error_pct"] = common[f"rel_error_g{group}_pct"]
    row["target_group_ce_ratio"] = common[f"ce_ratio_g{group}"]
    return row


def write_csv(rows, path):
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_error_volume_table_csv(rows, path):
    """Write the flux error / volume change table: one row per position,
    error % at p = 10, 1, 0.1 then volume change % (negative = removed).
    """
    by_pos = {}
    for r in rows:
        pos = (r["position_x"], r["position_y"])
        by_pos.setdefault(pos, {})[r["threshold_pct"]] = r

    thresholds_desc = sorted(kc.THRESHOLDS_PCT, reverse=True)  # e.g. [10, 1, 0.1]

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["position"]
            + [f"error_pct_p{p:g}" for p in thresholds_desc]
            + [f"volume_change_pct_p{p:g}" for p in thresholds_desc]
        )
        for pos in kc.ADJOINT_POSITIONS:
            row_out = [f"({pos[0]:g},{pos[1]:g})"]
            for p in thresholds_desc:
                row_out.append(by_pos[pos][p]["rel_error_total_pct"])
            for p in thresholds_desc:
                row_out.append(-by_pos[pos][p]["volume_reduction_pct"])
            writer.writerow(row_out)
    print(f"  Saved: {path}")


def _draw_flux_panel(ax, flux_field, position, title, vmin=None, vmax=None, bbox=None):
    """Log-scale forward flux heatmap with geometry overlay and optional bbox.

    An all-zero field is drawn as a flat panel rather than left blank.
    """
    positive = flux_field[flux_field > 0]
    if len(positive) == 0:
        floor = vmin if vmin is not None else 1e-30
        flat = np.full_like(flux_field.T, floor, dtype=float)
        im = ax.imshow(
            flat, origin='lower', extent=[0, kc.X_MAX, 0, kc.Y_MAX],
            aspect='equal', cmap='afmhot',
            norm=mcolors.LogNorm(vmin=floor, vmax=floor * 10),
        )
    else:
        plot_data = np.where(flux_field.T > 0, flux_field.T, np.nan)
        panel_vmin = vmin if vmin is not None else np.nanmin(positive)
        panel_vmax = vmax if vmax is not None else np.nanmax(positive)
        im = ax.imshow(
            plot_data, origin='lower', extent=[0, kc.X_MAX, 0, kc.Y_MAX],
            aspect='equal', cmap='afmhot',
            norm=mcolors.LogNorm(vmin=panel_vmin, vmax=panel_vmax),
        )
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('flux')

    if bbox is not None:
        from matplotlib.patches import Rectangle
        xlo, xhi, ylo, yhi = bbox
        ax.add_patch(Rectangle(
            (xlo, ylo), xhi - xlo, yhi - ylo,
            fill=False, edgecolor='cyan', lw=2.5, label='retained bbox',
        ))

    kc.add_geometry_overlay(ax)
    ax.plot(position[0], position[1], marker='x', color='red',
            markersize=8, markeredgewidth=3, label='detector')
    ax.legend(loc='upper right', fontsize=8, framealpha=0.6)
    ax.set_title(title, fontsize=10, fontweight='bold')


def plot_group_flux_bbox_grid(position, pct, cut_params, validation_outdir, outdir):
    """
    2x2: one panel per energy group g=1..4. Each panel is entirely
    self-consistent to that group — read from the GROUP-g-OPTIMIZED
    cut's own validation statepoint, plotting GROUP g's own flux (not
    total, not another group's), with THAT cut's bbox drawn on top,
    plus the duct/geometry outlines and the detector marker.
    """
    pos_tag = kc.pos_tag(position)
    thr_tag = kc.pct_tag(pct)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, g in zip(axes.flat, range(1, kc.N_GROUPS + 1)):
        run_dir = os.path.join(validation_outdir, pos_tag, kc.group_tag(g), thr_tag)
        sp_cut = find_statepoint(run_dir)
        _, mesh = kc.make_tally()
        flux_cut_by_group, _ = kc.extract_flux(sp_cut, mesh)

        bbox = cut_params[pos_tag]["groups"][str(g)]["thresholds"][f"{pct:g}"]["bbox"]

        _draw_flux_panel(
            ax, flux_cut_by_group[g], position,
            f'Group {g} ({kc.group_energy_label(g)}) flux — '
            f'{pct:g}% cut optimized for group {g}',
            bbox=bbox,
        )

    fig.suptitle(f'Case 1 (Kobayashi) — position {position}, {pct:g}% threshold: '
                 f'each group\'s own flux, from its own cut',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fname = os.path.join(outdir, f'group_flux_bbox_grid_{pos_tag}_{thr_tag}.png')
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fname}")


def plot_spectrum_figures(rows, outdir):
    """
    100%-stacked bar + flux-vs-energy line plot, one 2x2 figure each,
    showing how well the TOTAL-FIELD cut preserves the energy spectrum
    at each detector position and threshold. Total mode only — each row
    already carries baseline_g1..g4 and cut_g1..g4 for the same shared
    bbox, which is what makes "share of total" meaningful here (unlike
    --by_energy mode, where every target_group has its own separate
    bbox and there's no single geometry to slice four ways).
    """
    by_pos = {}
    for r in rows:
        pos = (r["position_x"], r["position_y"])
        by_pos.setdefault(pos, {})[r["threshold_pct"]] = r

    def group_values(row, prefix):
        return [row[f"{prefix}_g{g}"] for g in range(1, kc.N_GROUPS + 1)]

    thresholds = kc.THRESHOLDS_PCT
    group_energies_ev = kc.ADJ_SRC_ENERGIES

    # --- Figure A: 100%-stacked bar ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    group_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for ax, pos in zip(axes.flat, kc.ADJOINT_POSITIONS):
        any_row = next(iter(by_pos[pos].values()))
        baseline = group_values(any_row, "baseline")
        bar_labels = ["Original"] + [f"{p:g}%" for p in thresholds]
        all_shares = [[100 * v / sum(baseline) for v in baseline]]
        for p in thresholds:
            cut = group_values(by_pos[pos][p], "cut")
            all_shares.append([100 * v / sum(cut) for v in cut])
        all_shares = np.array(all_shares)  # (n_bars, N_GROUPS)

        bottom = np.zeros(len(bar_labels))
        for g in range(kc.N_GROUPS):
            ax.bar(bar_labels, all_shares[:, g], bottom=bottom,
                   color=group_colors[g], label=f"G{g + 1}")
            bottom += all_shares[:, g]

        ax.set_title(f"Position {pos}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Share of total flux (%)")
        ax.set_ylim(0, 100)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=kc.N_GROUPS,
               fontsize=11, framealpha=0.9)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fname_bar = os.path.join(outdir, "spectrum_stacked_bar.png")
    plt.savefig(fname_bar, dpi=150)
    plt.close()

    # --- Figure B: flux vs representative energy ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    line_colors = {"Original": "black", 0.1: "deepskyblue",
                    1.0: "gold", 10.0: "purple"}
    for ax, pos in zip(axes.flat, kc.ADJOINT_POSITIONS):
        any_row = next(iter(by_pos[pos].values()))
        baseline = group_values(any_row, "baseline")
        ax.plot(group_energies_ev, baseline, marker="o", linewidth=2.2,
                color=line_colors["Original"], label="Original")

        for p in thresholds:
            cut = group_values(by_pos[pos][p], "cut")
            ax.plot(group_energies_ev, cut, marker="o", linewidth=1.6,
                    color=line_colors.get(p, "gray"), label=f"{p:g}% cut")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Energy (eV)")
        ax.set_ylabel("Flux")
        ax.set_title(f"Position {pos}", fontsize=12, fontweight="bold")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(thresholds) + 1,
               fontsize=11, framealpha=0.9)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fname_line = os.path.join(outdir, "spectrum_line_plot.png")
    plt.savefig(fname_line, dpi=150)
    plt.close()

    print(f"  Saved: {fname_bar}")
    print(f"  Saved: {fname_line}")

    # --- Figure C: flux ratio (cut / baseline) vs representative energy ---
    # Normalizes every group to its own baseline, so G4 (tiny absolute
    # flux) sits on the same visual scale as G2 (dominant flux) instead
    # of vanishing — and a perfect cut is a flat line at 1.0, so the
    # three thresholds separate by how far they drop from that line
    # rather than bunching up near the spectrum's own peak.
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, pos in zip(axes.flat, kc.ADJOINT_POSITIONS):
        any_row = next(iter(by_pos[pos].values()))
        baseline = group_values(any_row, "baseline")

        ax.axhline(1.0, color="black", linewidth=1.2, linestyle="--",
                   label="Original (ratio = 1)")
        for p in thresholds:
            cut = group_values(by_pos[pos][p], "cut")
            flux_ratio = [c / b for c, b in zip(cut, baseline)]
            ax.plot(group_energies_ev, flux_ratio, marker="o", linewidth=1.8,
                    color=line_colors.get(p, "gray"), label=f"{p:g}% cut")

        ax.set_xscale("log")
        ax.set_xlabel("Energy (eV)")
        ax.set_ylabel("Flux ratio (cut / baseline)")
        ax.set_title(f"Position {pos}", fontsize=12, fontweight="bold")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(thresholds) + 1,
               fontsize=11, framealpha=0.9)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fname_ratio = os.path.join(outdir, "spectrum_flux_ratio.png")
    plt.savefig(fname_ratio, dpi=150)
    plt.close()
    print(f"  Saved: {fname_ratio}")

    # --- Figure D: per-group flux vs threshold, log y-axis ---
    # Tallies are volume-normalised (see build_base_model), so units are cm^-2.
    FLUX_UNIT_LABEL = "n\u00b7cm\u207b\u00b2\u00b7source\u207b\u00b9"

    # Large fonts: the figure is scaled down to column width
    plt.rcParams.update({
        "font.size":        16,
        "axes.titlesize":   18,
        "axes.titleweight": "bold",
        "axes.labelsize":   17,
        "xtick.labelsize":  15,
        "ytick.labelsize":  15,
        "legend.fontsize":  15,
        "lines.linewidth":  2.0,
        "lines.markersize": 7,
    })

    x_labels = ["Original"] + [f"{p:g}" for p in thresholds]
    x_pos = list(range(len(x_labels)))
    group_labels = [kc.group_energy_label(g) for g in range(1, kc.N_GROUPS + 1)]

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, pos in zip(axes.flat, kc.ADJOINT_POSITIONS):
        any_row = next(iter(by_pos[pos].values()))
        baseline = group_values(any_row, "baseline")

        for g in range(kc.N_GROUPS):
            ys = [baseline[g]] + [by_pos[pos][p][f"cut_g{g + 1}"] for p in thresholds]
            ax.plot(x_pos, ys, marker="o", color=group_colors[g],
                    label=group_labels[g])

        ys_tot = ([any_row["baseline_total"]]
                  + [by_pos[pos][p]["cut_total"] for p in thresholds])
        ax.plot(x_pos, ys_tot, marker="s", color="black", linestyle="--",
                label="Total")

        ax.set_yscale("log")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_title(f"{pos}")
        ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout(rect=[0.06, 0.13, 1, 1])

    # Centre the y label on the axes rather than the whole figure
    fig.canvas.draw()
    top_row_bbox = axes[0, 0].get_position()
    bottom_row_bbox = axes[1, 0].get_position()
    axes_center_y = (top_row_bbox.y1 + bottom_row_bbox.y0) / 2
    fig.supylabel(f"Forward flux at detector position\n[{FLUX_UNIT_LABEL}]",
                  x=0, y=axes_center_y, ha="center", va="center")

    fig.supxlabel("$p$", y=0.095)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(len(labels), 5), framealpha=0.9,
               bbox_to_anchor=(0.5, 0.012))

    fname_area = os.path.join(outdir, "spectrum_stacked_area.png")
    plt.savefig(fname_area, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fname_area}")


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    mode_str = "ENERGY-RESOLVED (per group)" if args.by_energy else "TOTAL FIELD"
    print("=" * 60)
    print(f"CASE 1 (KOBAYASHI) — COMPARISON: baseline vs cut detector flux [{mode_str}]")
    print("=" * 60)

    fwd_dir = os.path.join(args.method_outdir, "forward")
    sp_fwd = find_statepoint(fwd_dir)
    _, mesh = kc.make_tally()
    flux_fwd_by_group, flux_fwd_total, std_fwd_by_group, std_fwd_total = \
        kc.extract_flux_with_std(sp_fwd, mesh)
    baseline_runtime_sim = get_sim_runtime(sp_fwd)
    print(f"  Loaded base forward statepoint: {sp_fwd}")
    print(f"  Baseline simulation runtime: {baseline_runtime_sim:.3f} s")

    cut_params = load_cut_params(args.cutting_outdir, args.by_energy)
    print(f"  Loaded cut geometry params: {args.cutting_outdir}")
    print(f"  Original solid volume: {kc.ORIGINAL_SOLID_VOLUME:.1f} cm^3")

    rows = []
    if args.by_energy:
        for position in kc.ADJOINT_POSITIONS:
            for g in range(1, kc.N_GROUPS + 1):
                for pct in kc.THRESHOLDS_PCT:
                    print(f"\n  Comparing position {position}, group {g}, "
                          f"threshold {pct}% ...")
                    row = compare_case_energy(position, g, pct, flux_fwd_by_group,
                                               flux_fwd_total, args.validation_outdir,
                                               baseline_runtime_sim, cut_params)
                    rows.append(row)
                    print(f"    target_group_baseline={row['target_group_baseline']:.6e}  "
                          f"target_group_cut={row['target_group_cut']:.6e}  "
                          f"rel_error={row['target_group_rel_error_pct']:.3f}%  "
                          f"C/E={row['target_group_ce_ratio']:.4f}  "
                          f"runtime={row['cut_runtime_sim']:.3f}s "
                          f"(speedup {row['runtime_speedup']:.2f}x)  "
                          f"volume_reduction={row['volume_reduction_pct']:.1f}%")
    else:
        for position in kc.ADJOINT_POSITIONS:
            for pct in kc.THRESHOLDS_PCT:
                print(f"\n  Comparing position {position}, threshold {pct}% ...")
                row = compare_case_total(position, pct, flux_fwd_by_group,
                                          flux_fwd_total, std_fwd_by_group,
                                          std_fwd_total, args.validation_outdir,
                                          baseline_runtime_sim, cut_params)
                rows.append(row)
                print(f"    baseline_total={row['baseline_total']:.6e}  "
                      f"cut_total={row['cut_total']:.6e}  "
                      f"rel_error={row['rel_error_total_pct']:.3f}%  "
                      f"sig={row['significance_sigma_total']:.2f}sigma  "
                      f"C/E={row['ce_ratio_total']:.4f}  "
                      f"runtime={row['cut_runtime_sim']:.3f}s "
                      f"(speedup {row['runtime_speedup']:.2f}x)  "
                      f"volume_reduction={row['volume_reduction_pct']:.1f}%")

    csv_name = "comparison_summary_energy.csv" if args.by_energy else "comparison_summary.csv"
    json_name = "comparison_summary_energy.json" if args.by_energy else "comparison_summary.json"
    csv_path = os.path.join(args.outdir, csv_name)
    write_csv(rows, csv_path)
    print(f"\nSaved: {csv_path}")

    json_path = os.path.join(args.outdir, json_name)
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved: {json_path}")

    if args.by_energy:
        plot_group_flux_bbox_grid(
            tuple(args.highlight_position), args.highlight_threshold,
            cut_params, args.validation_outdir, args.outdir,
        )
    else:
        plot_spectrum_figures(rows, args.outdir)
        write_error_volume_table_csv(
            rows, os.path.join(args.outdir, "error_volume_table.csv"),
        )

    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()