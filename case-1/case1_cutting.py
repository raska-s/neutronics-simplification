"""
case1_cutting.py
=================
Case 1 (Kobayashi Problem 3), step 2: contributon field, thresholds and cuts.

Two modes, selected by --by_energy:

Default: for each detector position, computes the total (energy-summed)
contributon field, finds the bounding box for p = 0.1, 1 and 10 %, and
writes cut_geometry_params.json plus contour and bbox plots.

--by_energy: the same, per energy group, writing
cut_geometry_params_energy.json.

The maximum is taken over the whole domain, including the void duct.

Usage:
    python case1_cutting.py --method_outdir results_case1 --outdir results_case1_cutting
    python case1_cutting.py --method_outdir results_case1 --by_energy
"""
import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import kobayashi_common as kc


def parse_args():
    p = argparse.ArgumentParser(
        description="Case 1 (Kobayashi) — contributon, contours, cut bboxes, plots",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--method_outdir", type=str, default="results_case1",
                   help="Output dir from case_1_method.py")
    p.add_argument("--outdir", type=str, default=None,
                   help="Default: results_case1_cutting, or "
                        "results_case1_cutting_energy if --by_energy")
    p.add_argument("--by_energy", action="store_true", default=False,
                   help="Energy-resolved mode: separate bbox per energy "
                        "group (4 groups x 4 positions x 3 thresholds = "
                        "48 cases), instead of the default total-field "
                        "12-case mode")
    args = p.parse_args()
    if args.outdir is None:
        args.outdir = "results_case1_cutting_energy" if args.by_energy \
            else "results_case1_cutting"
    return args


def find_statepoint(directory):
    """Locate the (single) statepoint*.h5 file in a run directory."""
    import glob
    matches = sorted(glob.glob(os.path.join(directory, "statepoint.*.h5")))
    if not matches:
        raise FileNotFoundError(f"No statepoint found in {directory}")
    return matches[-1]


def bbox_from_mask(mask):
    """
    Axis-aligned bounding box (xlo, xhi, ylo, yhi) in physical units
    covering every True cell in a boolean (nx, ny) mask.
    """
    xs_idx = np.where(mask.any(axis=1))[0]
    ys_idx = np.where(mask.any(axis=0))[0]
    if len(xs_idx) == 0 or len(ys_idx) == 0:
        return None
    x_lo = float(xs_idx.min()) * kc.PITCH
    x_hi = float(xs_idx.max() + 1) * kc.PITCH
    y_lo = float(ys_idx.min()) * kc.PITCH
    y_hi = float(ys_idx.max() + 1) * kc.PITCH
    return (x_lo, x_hi, y_lo, y_hi)


def _draw_contour_panel(ax, contributon_field, position, thresholds_abs, group=None,
                         vmin=None, vmax=None, colorbar=True, legend=True,
                         tick_fontsize=None, label_fontsize=None,
                         clabel_fontsize=9, legend_fontsize=8, marker_size=12):
    """Draw one contributon heatmap with threshold contours onto `ax`.

    Returns the image so a shared colorbar can be built. Pass
    label_fontsize=None to leave axis labels to the caller.
    """
    plot_data = contributon_field.copy().T  # -> (ny, nx) for imshow
    plot_data_masked = np.where(plot_data > 0, plot_data, np.nan)

    im = None
    finite = plot_data_masked[np.isfinite(plot_data_masked)]
    if len(finite) > 0:
        panel_vmin = vmin if vmin is not None else np.nanmin(finite)
        panel_vmax = vmax if vmax is not None else np.nanmax(finite)
        im = ax.imshow(
            plot_data_masked, origin='lower', extent=[0, kc.X_MAX, 0, kc.Y_MAX],
            aspect='equal', cmap='afmhot',
            norm=mcolors.LogNorm(vmin=panel_vmin, vmax=panel_vmax),
        )
        if colorbar:
            cbar = plt.colorbar(im, ax=ax, shrink=0.8)
            cbar.set_label('contributon flux')

    xs = np.linspace(0, kc.X_MAX, contributon_field.shape[0])
    ys = np.linspace(0, kc.Y_MAX, contributon_field.shape[1])
    X, Y = np.meshgrid(xs, ys)
    Z = np.where(contributon_field.T > 0, contributon_field.T, np.nan)

    levels = sorted(thresholds_abs)
    labels = {v: f"{p:g}%" for v, p in zip(sorted(thresholds_abs), kc.THRESHOLDS_PCT)}
    cs = ax.contour(X, Y, Z, levels=levels, colors='black', linewidths=1.3)
    fmt = {lvl: labels[lvl] for lvl in cs.levels if lvl in labels}
    ax.clabel(cs, fmt=fmt, fontsize=clabel_fontsize)

    kc.add_geometry_overlay(ax)
    ax.plot(position[0], position[1], marker='x', color='red',
            markersize=marker_size * 0.6, markeredgewidth=3.5,
            label='detector')
    if legend:
        ax.legend(loc='upper right', fontsize=legend_fontsize, framealpha=0.6)

    if tick_fontsize is not None:
        ax.tick_params(axis='both', labelsize=tick_fontsize)
    if label_fontsize is not None:
        ax.set_xlabel('X [cm]', fontsize=label_fontsize)
        ax.set_ylabel('Y [cm]', fontsize=label_fontsize)
    else:
        ax.set_xlabel('')
        ax.set_ylabel('')

    return im


def plot_contours(contributon_field, position, thresholds_abs, outdir,
                   group=None):
    """log10(contributon) heatmap with only the 3 real threshold contours.
    Single-position, saved individually, own colorbar, default sizing,
    own per-panel X/Y labels (not part of a shared-label grid)."""
    tag = kc.pos_tag(position)
    fname_suffix = f"_{kc.group_tag(group)}" if group is not None else ""
    title_suffix = f", group {group} ({kc.group_energy_label(group)})" \
        if group is not None else ""

    fig, ax = plt.subplots(figsize=(9, 6))
    _draw_contour_panel(ax, contributon_field, position, thresholds_abs, group=group,
                        label_fontsize=11)
    ax.set_title(f'Position {position}{title_suffix}\n'
                 f'(0.1% / 1% / 10% of domain max)', fontsize=11, fontweight='bold')

    fname = os.path.join(outdir, f'contour_{tag}{fname_suffix}.png')
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Saved: {fname}")


def plot_contour_grid(fields_by_position, outdir):
    """2x2 contour figure, one panel per detector position, shared colorbar.

    fields_by_position: {position: (contributon_field, thresholds_abs)}.
    """
    LABEL_FONTSIZE = 26   # shared X/Y axis titles
    TICK_FONTSIZE = 20
    CLABEL_FONTSIZE = 16
    LEGEND_FONTSIZE = 20
    MARKER_SIZE = 30

    all_positive = np.concatenate([
        field[field > 0].ravel() for field, _ in fields_by_position.values()
    ])
    vmin, vmax = float(np.nanmin(all_positive)), float(np.nanmax(all_positive))

    fig, axes = plt.subplots(2, 2, figsize=(16, 9.5), constrained_layout=True)
    im = None
    for ax, position in zip(axes.flat, kc.ADJOINT_POSITIONS):
        contributon_field, thresholds_abs = fields_by_position[position]
        im = _draw_contour_panel(
            ax, contributon_field, position, thresholds_abs,
            vmin=vmin, vmax=vmax, colorbar=False, legend=False,
            tick_fontsize=TICK_FONTSIZE, label_fontsize=None,
            clabel_fontsize=CLABEL_FONTSIZE, legend_fontsize=LEGEND_FONTSIZE,
            marker_size=MARKER_SIZE,
        )

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, pad=0.02)
    cbar.set_label('contributon flux', fontsize=LABEL_FONTSIZE)
    cbar.ax.tick_params(labelsize=TICK_FONTSIZE, labelrotation=45)

    # Centre the x label on the panels, excluding the colorbar
    lefts = [ax.get_position().x0 for ax in axes.flat]
    rights = [ax.get_position().x1 for ax in axes.flat]
    panel_center_x = (min(lefts) + max(rights)) / 2

    fig.supxlabel('X [cm]', fontsize=LABEL_FONTSIZE, x=panel_center_x)
    fig.supylabel('Y [cm]', fontsize=LABEL_FONTSIZE)

    fname = os.path.join(outdir, 'contour_grid.png')
    plt.savefig(fname, dpi=150, pad_inches=0.05)
    plt.close()
    print(f"  Saved: {fname}")


def plot_bboxes(position, bboxes_by_pct, outdir, group=None):
    """Separate plot: geometry overlay + the 3 retained-region bboxes."""
    tag = kc.pos_tag(position)
    fname_suffix = f"_{kc.group_tag(group)}" if group is not None else ""
    title_suffix = f", group {group} ({kc.group_energy_label(group)})" \
        if group is not None else ""

    fig, ax = plt.subplots(figsize=(9, 6))
    kc.add_geometry_overlay(ax)

    # Threshold colours, shared with the Case 2 and 3 figures
    colors = {0.1: '#AE6017', 1.0: '#93CEBA', 10.0: '#6F51AD'}
    for pct in kc.THRESHOLDS_PCT:
        bbox = bboxes_by_pct[pct]
        if bbox is None:
            continue
        xlo, xhi, ylo, yhi = bbox
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle(
            (xlo, ylo), xhi - xlo, yhi - ylo,
            fill=False, edgecolor=colors.get(pct, 'white'), lw=2,
            label=f'p = {pct:g}',
        ))

    ax.plot(position[0], position[1], marker='x', color='red',
            markersize=8, markeredgewidth=3, label='detector')
    ax.legend(loc='upper right', fontsize=8, framealpha=0.6)
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_title(f'Retained bbox per threshold — position {position}{title_suffix}',
                 fontsize=11, fontweight='bold')

    fname = os.path.join(outdir, f'bbox_{tag}{fname_suffix}.png')
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Saved: {fname}")


def plot_bbox_grid(bboxes_by_position, outdir):
    """2x2 figure of the retained bboxes, one panel per detector position.

    bboxes_by_position: {position: {pct: bbox}}.
    """
    from matplotlib.patches import Rectangle
    colors = {0.1: '#AE6017', 1.0: '#93CEBA', 10.0: '#6F51AD'}
    LABEL_FONTSIZE = 30   # shared X/Y axis titles
    TICK_FONTSIZE = 22
    ANNOT_FONTSIZE = 22
    LEGEND_FONTSIZE = 26
    MARKER_SIZE = 32

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    for ax, position in zip(axes.flat, kc.ADJOINT_POSITIONS):
        kc.add_solid_shading(ax)
        kc.add_geometry_overlay(ax)
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.tick_params(axis='both', labelsize=TICK_FONTSIZE)

        bboxes_by_pct = bboxes_by_position[position]
        for pct in kc.THRESHOLDS_PCT:
            bbox = bboxes_by_pct[pct]
            if bbox is None:
                continue
            xlo, xhi, ylo, yhi = bbox
            ax.add_patch(Rectangle(
                (xlo, ylo), xhi - xlo, yhi - ylo,
                fill=False, edgecolor=colors.get(pct, 'white'), lw=5,
                label=f'p = {pct:g}',
            ))

        ax.plot(position[0], position[1], marker='x', color='red',
                markersize=MARKER_SIZE * 0.6, markeredgewidth=3.5,
                label='detector')
        ax.annotate(
            f'({position[0]}, {position[1]})', xy=position, xytext=(-10, 0),
            textcoords='offset points', fontsize=ANNOT_FONTSIZE,
            fontweight='bold', color='black', ha='right', va='center',
        )

    # One shared legend for the threshold boxes
    handles, labels = axes.flat[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    order = ['p = 0.1', 'p = 1', 'p = 10']
    ordered_labels = [l for l in order if l in by_label]
    ordered_handles = [by_label[l] for l in ordered_labels]
    fig.legend(ordered_handles, ordered_labels, loc='lower center',
               ncol=3, fontsize=LEGEND_FONTSIZE, framealpha=0.85, markerscale=1.3,
               bbox_to_anchor=(0.52, 0.035))

    fig.supxlabel('X [cm]', fontsize=LABEL_FONTSIZE, y=0.005)
    fig.supylabel('Y [cm]', fontsize=LABEL_FONTSIZE)

    plt.tight_layout(rect=[0.02, 0.10, 1, 1])
    fname = os.path.join(outdir, 'bbox_all_positions.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Saved: {fname}")


def compute_thresholds_and_bboxes(contributon_field, position, group,
                                   outdir):
    """Find the domain maximum and the bbox at each threshold, and plot them.

    Returns (thresholds_dict, bboxes_by_pct).
    """
    domain_max = float(contributon_field.max())
    label = f"position {position}" if group is None else \
        f"position {position}, group {group} ({kc.group_energy_label(group)})"
    print(f"  [{label}] Domain max contributon (incl. voids): {domain_max:.6e}")

    thresholds_abs = {}
    bboxes_by_pct = {}
    thresholds_out = {}

    for pct in kc.THRESHOLDS_PCT:
        frac = pct / 100.0
        threshold_value = frac * domain_max
        thresholds_abs[threshold_value] = pct
        mask = contributon_field >= threshold_value
        bbox = bbox_from_mask(mask)
        bboxes_by_pct[pct] = bbox

        source_contained = None
        detector_contained = None
        if bbox is not None:
            source_contained = kc.check_source_footprint(
                bbox, position=position, threshold_pct=pct, group=group,
            )
            detector_contained = kc.check_detector_containment(
                bbox, position=position, threshold_pct=pct, group=group,
            )

        print(f"    Threshold {pct:g}% -> value={threshold_value:.6e}, "
              f"bbox={bbox}, source_contained={source_contained}, "
              f"detector_contained={detector_contained}")

        thresholds_out[f"{pct:g}"] = {
            "threshold_value": threshold_value,
            "bbox": bbox,
            "source_contained": source_contained,
            "detector_contained": detector_contained,
        }

    plot_contours(contributon_field, position, thresholds_abs, outdir, group=group)
    plot_bboxes(position, bboxes_by_pct, outdir, group=group)

    return domain_max, thresholds_out


def process_position_total(position, flux_fwd_total, method_outdir, outdir):
    tag = kc.pos_tag(position)
    print("\n" + "=" * 60)
    print(f"POSITION {position}")
    print("=" * 60)

    adj_dir = os.path.join(method_outdir, "adjoint", tag)
    sp_adj = find_statepoint(adj_dir)
    _, mesh = kc.make_tally()
    _, flux_adj_total = kc.extract_flux(sp_adj, mesh)

    contributon_total = flux_fwd_total * flux_adj_total
    domain_max, thresholds_out = compute_thresholds_and_bboxes(
        contributon_total, position, None, outdir,
    )

    result = {"position": list(position), "domain_max": domain_max,
              "thresholds": thresholds_out}
    return result, contributon_total


def process_position_energy(position, flux_fwd_by_group, method_outdir, outdir):
    tag = kc.pos_tag(position)
    print("\n" + "=" * 60)
    print(f"POSITION {position} (energy-resolved)")
    print("=" * 60)

    adj_dir = os.path.join(method_outdir, "adjoint", tag)
    sp_adj = find_statepoint(adj_dir)
    _, mesh = kc.make_tally()
    flux_adj_by_group, _ = kc.extract_flux(sp_adj, mesh)

    groups_out = {}
    for g in range(1, kc.N_GROUPS + 1):
        contributon_g = flux_fwd_by_group[g] * flux_adj_by_group[g]
        domain_max, thresholds_out = compute_thresholds_and_bboxes(
            contributon_g, position, g, outdir,
        )
        groups_out[str(g)] = {"domain_max": domain_max, "thresholds": thresholds_out}

    return {"position": list(position), "groups": groups_out}


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    mode_str = "ENERGY-RESOLVED (per group)" if args.by_energy else "TOTAL FIELD"
    print("=" * 60)
    print(f"CASE 1 (KOBAYASHI) — CUTTING: contributon, contours, bboxes [{mode_str}]")
    print("=" * 60)

    fwd_dir = os.path.join(args.method_outdir, "forward")
    sp_fwd = find_statepoint(fwd_dir)
    _, mesh = kc.make_tally()
    flux_fwd_by_group, flux_fwd_total = kc.extract_flux(sp_fwd, mesh)
    print(f"  Loaded base forward statepoint: {sp_fwd}")

    all_results = {}
    contributon_fields = {}  # total-field mode only: {position: field}
    for position in kc.ADJOINT_POSITIONS:
        if args.by_energy:
            result = process_position_energy(
                position, flux_fwd_by_group, args.method_outdir, args.outdir,
            )
        else:
            result, field = process_position_total(
                position, flux_fwd_total, args.method_outdir, args.outdir,
            )
            contributon_fields[position] = field
        all_results[kc.pos_tag(position)] = result

    json_name = "cut_geometry_params_energy.json" if args.by_energy \
        else "cut_geometry_params.json"
    json_path = os.path.join(args.outdir, json_name)
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved cut geometry parameters: {json_path}")

    # --- Combined figures (total-field mode only) ------------------------
    if not args.by_energy:
        def _thresholds_abs_from(thresholds_out):
            """Rebuild the {threshold_value: pct} dict _draw_contour_panel
            needs, from the thresholds_out dict already saved into JSON."""
            return {thresholds_out[f"{pct:g}"]["threshold_value"]: pct
                    for pct in kc.THRESHOLDS_PCT}

        fields_by_position = {}
        bboxes_by_position = {}
        for position in kc.ADJOINT_POSITIONS:
            tag = kc.pos_tag(position)
            thresholds_out = all_results[tag]["thresholds"]
            fields_by_position[position] = (
                contributon_fields[position], _thresholds_abs_from(thresholds_out),
            )
            bboxes_by_position[position] = {
                pct: thresholds_out[f"{pct:g}"]["bbox"] for pct in kc.THRESHOLDS_PCT
            }
        plot_contour_grid(fields_by_position, args.outdir)
        plot_bbox_grid(bboxes_by_position, args.outdir)

    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()