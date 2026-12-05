"""
Case 2 (two-storey building): compare cut against base
======================================================
For each room and threshold, compares the forward flux in the detector room
(total and per group) between the base run and the run on the cut geometry,
and reports each OpenMC runtime timer with speedup = base / cut.

Solid volume change is computed separately with compute_step_volumes.py.

Expected layout:
  <results_root>/base/forward/statepoint.*.h5
  <results_root>/<room>/bbox_<label>/forward/statepoint.*.h5                (--boundary fix_bound)
  <results_root>/autobounds/<room>/bbox_<label>/forward/statepoint.*.h5     (--boundary autobounds)

Usage
-----
  python case2_comparison.py --results_root results \
      --boundary autobounds --out compare/case2_autobounds.csv \
      --plot compare/case2_flux_by_energy.png
"""
import openmc
import numpy as np
import argparse
import glob
import os
import csv

ENERGY_EDGES = [0.0, 1.0e5, 1.0e6, 5.0e6, 20.0e6]  # eV

ROOMS = {
    "bedroom2":  "air_1_bedroom2",
    "reception": "air_0_reception",
}

# Display names used in the paper (figures/tables), keyed by ROOMS key.
ROOM_DISPLAY_NAMES = {
    "reception": "Room 1",
    "bedroom2":  "Room 4",
}

# Panel order in the plot, left to right.
ROOM_PLOT_ORDER = ["reception", "bedroom2"]

DETECTOR_BOUNDS = {
    "air_1_bedroom2":  {"lower": (135.0, 455.0, 285.0), "upper": (475.0, 875.0, 535.0)},
    "air_0_reception": {"lower": (135.0, 25.0,  0.0),   "upper": (475.0, 445.0, 260.0)},
}

THRESHOLDS_PCT = [0.1, 1.0, 10.0]  # percent of the maximum contributon

# Energy-group legend labels, derived from ENERGY_EDGES for consistency with
# Case 1's figure. Order matches the tally's group index (g1..gN).
GROUP_LABELS = [
    "0 eV - 100 keV",
    "100 keV - 1 MeV",
    "1 MeV - 5 MeV",
    "5 MeV - 20 MeV",
]
# Muted palette, shared with Case 1 and Case 3 so the energy groups are
# signalled by the same colour in every figure in the paper.
GROUP_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

# Large fonts: the figure is scaled down to column width
PLOT_RCPARAMS = {
    "font.size":        16,
    "axes.titlesize":   18,
    "axes.titleweight": "bold",
    "axes.labelsize":   17,
    "xtick.labelsize":  15,
    "ytick.labelsize":  15,
    "legend.fontsize":  15,
    "lines.linewidth":  2.0,
    "lines.markersize": 7,
}


def pct_to_label(p):
    if p < 1.0:
        return "pt" + str(p).replace("0.", "") + "percent"
    return str(int(p)) + "percent"


def latest_statepoint(folder):
    sps = glob.glob(os.path.join(folder, "statepoint.*.h5"))
    if not sps:
        return None
    return max(sps, key=lambda p: int(p.split(".")[-2]))


def get_runtimes(sp_path):
    """All runtime timers (seconds) from a statepoint."""
    with openmc.StatePoint(sp_path) as sp:
        return dict(sp.runtime)


def _safe_key(key):
    """'total initialization' -> 'total_initialization', for CSV field names."""
    return key.replace(" ", "_")


def detector_flux(sp_path, det):
    """Return (total_flux, total_unc, per_group_flux, per_group_unc) summed
    over voxels inside the detector box."""
    sp = openmc.StatePoint(sp_path)
    t = sp.get_tally(name="mesh_flux")
    mf = next(f for f in t.filters if isinstance(f, openmc.MeshFilter))
    ef = next(f for f in t.filters if isinstance(f, openmc.EnergyFilter))
    mesh = mf.mesh
    ll = np.array(mesh.lower_left, float)
    ur = np.array(mesh.upper_right, float)
    nx, ny, nz = [int(d) for d in mesh.dimension]
    edges = np.array(ef.values, float)
    ne = len(edges) - 1

    d = (ur - ll) / np.array([nx, ny, nz])
    idx = np.arange(nx * ny * nz)
    ix = idx % nx
    iy = (idx // nx) % ny
    iz = idx // (nx * ny)
    cx = ll[0] + (ix + 0.5) * d[0]
    cy = ll[1] + (iy + 0.5) * d[1]
    cz = ll[2] + (iz + 0.5) * d[2]
    lo, hi = det["lower"], det["upper"]
    mask = ((cx >= lo[0]) & (cx <= hi[0]) &
            (cy >= lo[1]) & (cy <= hi[1]) &
            (cz >= lo[2]) & (cz <= hi[2]))

    flux = t.mean.reshape(nx * ny * nz, ne)
    unc = t.std_dev.reshape(nx * ny * nz, ne)
    per_group = flux[mask].sum(axis=0)
    per_group_unc = np.sqrt((unc[mask] ** 2).sum(axis=0))
    total = per_group.sum()
    total_unc = np.sqrt((per_group_unc ** 2).sum())
    n_matched = int(mask.sum())
    return total, total_unc, per_group, per_group_unc, n_matched


def make_plot(rows, out_path, show_total=True):
    """Per-group forward flux at each detector vs threshold (log y-axis),
    one panel per room.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(PLOT_RCPARAMS)

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if not ok_rows:
        print("  No successful comparisons to plot, skipping plot")
        return

    rooms = [r for r in ROOM_PLOT_ORDER
             if any(row["room"] == r for row in ok_rows)]
    # include any room not in the explicit order, so nothing is silently dropped
    rooms += [r for r in ROOMS
              if r not in rooms and any(row["room"] == r for row in ok_rows)]

    fig, axes = plt.subplots(1, len(rooms), figsize=(5.5 * len(rooms), 4.8),
                             squeeze=False)

    for ax, room in zip(axes[0], rooms):
        room_rows = sorted([r for r in ok_rows if r["room"] == room],
                           key=lambda r: r["threshold_pct"])
        if not room_rows:
            continue

        # x positions: Original (baseline), then each threshold by increasing p
        xs = list(range(len(room_rows) + 1))
        xlabels = ["Original"] + [f"{r['threshold_pct']:g}" for r in room_rows]

        n_groups = sum(1 for k in room_rows[0] if k.startswith("base_flux_g"))
        for g in range(n_groups):
            base_v = room_rows[0][f"base_flux_g{g + 1}"]
            ys = [base_v] + [r[f"cut_flux_g{g + 1}"] for r in room_rows]
            label = GROUP_LABELS[g] if g < len(GROUP_LABELS) else f"g{g + 1}"
            ax.plot(xs, ys, marker="o",
                    color=GROUP_COLORS[g % len(GROUP_COLORS)], label=label)

        if show_total:
            base_tot = room_rows[0]["base_total_flux"]
            ys_tot = [base_tot] + [r["cut_total_flux"] for r in room_rows]
            ax.plot(xs, ys_tot, marker="s", color="black",
                    linestyle="--", label="Total")

        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels)
        ax.set_xlabel(r"$p$")
        ax.set_title(ROOM_DISPLAY_NAMES.get(room, room))
        ax.grid(True, which="both", alpha=0.3)

    axes[0][0].set_ylabel("Forward flux at\n"
                          "detector position\n"
                          r"[n$\cdot$cm$^{-2}\cdot$source$^{-1}$]")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(len(labels), 3), frameon=True)
    fig.tight_layout(rect=[0, 0.20, 1, 1])

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Case 2 house — compare cut vs. baseline forward flux",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--boundary", choices=["fix_bound", "autobounds"], default="fix_bound",
                         help="Which vacuum-boundary treatment's cut runs to read (ignored with --base_per_room)")
    parser.add_argument("--base_per_room", action="store_true",
                         help="Baseline lives at <results_root>/<room>/base/forward/ instead of "
                              "a single shared <results_root>/base/forward/")
    parser.add_argument("--plot", default=None,
                         help="Path to write the per-group flux figure (PNG/PDF). "
                              "Log y-axis, one panel per room. Requires matplotlib.")
    parser.add_argument("--no_plot_total", action="store_true", default=False,
                         help="Omit the dashed total-flux line from --plot.")
    args = parser.parse_args()

    shared_base_sp = None
    shared_base_runtimes = None
    if not args.base_per_room:
        base_dir = os.path.join(args.results_root, "base", "forward")
        shared_base_sp = latest_statepoint(base_dir)
        if shared_base_sp is None:
            raise SystemExit(f"No baseline statepoint found in {base_dir}")
        print(f"Baseline statepoint (shared): {shared_base_sp}")
        shared_base_runtimes = get_runtimes(shared_base_sp)

    rows = []
    for room, detector_tag in ROOMS.items():
        det = DETECTOR_BOUNDS[detector_tag]

        if args.base_per_room:
            base_dir = os.path.join(args.results_root, room, "base", "forward")
            base_sp = latest_statepoint(base_dir)
            if base_sp is None:
                print(f"  [{room}] MISSING per-room baseline at {base_dir}, skipping room")
                continue
            base_runtimes = get_runtimes(base_sp)
        else:
            base_sp = shared_base_sp
            base_runtimes = shared_base_runtimes

        base_total, base_total_unc, base_g, base_g_unc, base_n = detector_flux(base_sp, det)
        print(f"\n=== Room: {room} (detector: {detector_tag}, boundary: {args.boundary}) ===")
        print(f"  Baseline: {base_sp}")
        print(f"  Baseline total flux: {base_total:.4e} +/- {base_total_unc:.4e}  ({base_n} voxels matched)")
        print(f"  Baseline runtime breakdown:")
        for key in sorted(base_runtimes):
            print(f"    {key:24s} {base_runtimes[key]:10.3f} s")
        if base_n == 0:
            print(f"  WARNING: 0 voxels matched the detector box -- likely a units/scale mismatch "
                  f"between DETECTOR_BOUNDS (cm) and this run's mesh. Results below are not trustworthy.")

        for p in THRESHOLDS_PCT:
            label = pct_to_label(p)
            boundary_subdir = "" if (args.base_per_room or args.boundary == "fix_bound") else args.boundary
            cut_dir = os.path.join(args.results_root, boundary_subdir, room, f"bbox_{label}", "forward")
            cut_sp = latest_statepoint(cut_dir)

            row = {"room": room, "detector": detector_tag, "threshold_pct": p,
                   "boundary": args.boundary, "base_per_room": args.base_per_room}

            if cut_sp is None:
                print(f"  [{label}] MISSING statepoint at {cut_dir}")
                row["status"] = "missing_statepoint"
                rows.append(row)
                continue

            cut_total, cut_total_unc, cut_g, cut_g_unc, cut_n = detector_flux(cut_sp, det)
            cut_runtimes = get_runtimes(cut_sp)
            rel_error_pct = 100.0 * (cut_total - base_total) / base_total
            combined_unc = np.sqrt(base_total_unc**2 + cut_total_unc**2)
            sigma = abs(cut_total - base_total) / combined_unc if combined_unc > 0 else float("nan")

            row["status"] = "ok"
            row["base_total_flux"] = base_total
            row["cut_total_flux"] = cut_total
            row["cut_total_unc"] = cut_total_unc
            row["rel_error_pct"] = rel_error_pct
            row["sigma"] = sigma
            row["n_voxels_matched"] = cut_n

            all_keys = sorted(set(base_runtimes) | set(cut_runtimes))
            for key in all_keys:
                skey = _safe_key(key)
                bval = base_runtimes.get(key)
                cval = cut_runtimes.get(key)
                row[f"base_runtime_{skey}"] = bval
                row[f"cut_runtime_{skey}"] = cval
                row[f"speedup_{skey}"] = (bval / cval) if (bval is not None and cval) else float("nan")

            for g in range(len(base_g)):
                base_gv = base_g[g]
                cut_gv = cut_g[g]
                g_err = 100.0 * (cut_gv - base_gv) / base_gv if base_gv != 0 else float("nan")
                row[f"base_flux_g{g+1}"] = base_gv
                row[f"cut_flux_g{g+1}"] = cut_gv
                row[f"rel_error_pct_g{g+1}"] = g_err

            flag = "" if cut_n > 0 else "  [0 VOXELS MATCHED]"
            print(f"  [{label:12s}] rel_error={rel_error_pct:+.2f}%  sigma={sigma:.1f}{flag}")
            for key in all_keys:
                skey = _safe_key(key)
                bval = row[f"base_runtime_{skey}"]
                cval = row[f"cut_runtime_{skey}"]
                spd = row[f"speedup_{skey}"]
                bstr = f"{bval:8.3f}s" if bval is not None else "     n/a"
                cstr = f"{cval:8.3f}s" if cval is not None else "     n/a"
                print(f"      {key:24s} base={bstr}  cut={cstr}  speedup={spd:5.2f}x")
            rows.append(row)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row.keys()},
                         key=lambda k: (k != "room", k != "detector", k != "threshold_pct",
                                        k != "boundary", k != "base_per_room", k))
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {args.out}")

    if args.plot:
        make_plot(rows, args.plot, show_total=not args.no_plot_total)