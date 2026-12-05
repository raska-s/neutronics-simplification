"""
Case 3 (ST-FNSF): compare each cut geometry against the base geometry.

Reads the base run and the autobound cut runs under --results_root, and
reports the forward flux in the mesh voxel containing the detector (total and
per group), its uncertainty, and each OpenMC runtime timer (speedup = base /
cut).

--block N averages the N x N x N voxels centred on the detector (N odd).
Because neighbouring bins are correlated and the statepoint holds no
covariance, the uncertainty of a block mean is reported as a range between
the independent (optimistic) and fully correlated (conservative) limits.

Outputs (all optional):
  --csv PATH               per-run group flux, uncertainties and runtimes
  --flux_csv PATH          group flux per threshold (input to the energy figure)
  --error_volume_csv PATH  flux error % and solid volume change % per threshold
  --plot PATH              forward flux by energy group vs threshold

Solid volumes (SOLID_VOLUME_M3) come from the Cubit geometry, not the
statepoints.
"""
import argparse
import csv
import glob
import os
import re
import numpy as np
import openmc

DETECTOR = np.array([150.0, 49.0, 307.0])  # cm
DEFAULT_RESULTS_ROOT = "results"
BASELINE_LABEL = "baseline/forward"
KEPT_PREFIX = "autobound/"  # only autobound runs (plus the baseline) are compared

# Labels of runs whose tallies are not volume-normalised (divided by voxel volume)
NEEDS_VOXEL_CORRECTION = set()

# Threshold as a fraction (file names, 'cut_min0.001') -> p in percent
THRESHOLD_P = {
    "0.001": "1e-1",
    "0.0001": "1e-2",
    "0.00001": "1e-3",
    "0.000001": "1e-4",
}

# Solid volume [m^3] of each geometry, from Cubit
SOLID_VOLUME_M3 = {"1e-1": 2.4, "1e-2": 24.0, "1e-3": 60.0, "1e-4": 84.0}
BASELINE_SOLID_VOLUME_M3 = 92.0

# Values reported in the paper, printed alongside --error_volume_csv as a check
PUBLISHED_ERROR_VOLUME = {
    "1e-1": (588.8, -97.4),
    "1e-2": (-15.4, -73.8),
    "1e-3": (-7.3, -35.0),
    "1e-4": (-1.3, -8.4),
}

# Energy-group labels and colours, shared with Cases 1 and 2
GROUP_LABELS = [
    "0 eV - 100 keV",
    "100 keV - 1 MeV",
    "1 MeV - 5 MeV",
    "5 MeV - 20 MeV",
]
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

FLUX_UNIT_LABEL = "n\u00b7cm\u207b\u00b2\u00b7source\u207b\u00b9"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--block", type=int, default=1,
                   help="Edge length in voxels of the cubic averaging block centred on "
                        "the detector voxel. Must be odd. 1 = single voxel (default).")
    p.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT,
                   help="Root directory searched recursively for statepoint.200.h5")
    p.add_argument("--baseline_path", default=None,
                   help="Explicit path to the baseline statepoint (or its directory). Use "
                        "this when the baseline is not under --results_root. Defaults to "
                        "'baseline/forward' under --results_root.")
    p.add_argument("--csv", default=None,
                   help="Write per-run group flux (mean + both uncertainty bounds + full "
                        "runtime breakdown) here.")
    p.add_argument("--flux_csv", default=None,
                   help="Write the Original/1e-4/1e-3/1e-2/1e-1 group-flux pivot here.")
    p.add_argument("--error_volume_csv", default=None,
                   help="Write the flux-error%%/volume-change%%/runtime-speedup-per-timer table here.")
    p.add_argument("--plot", default=None,
                   help="Save the by-energy flux plot to this path (png/pdf).")
    p.add_argument("--no_plot_total", action="store_true", default=False,
                   help="Omit the dashed total-flux line from --plot.")
    args = p.parse_args()
    if args.block < 1 or args.block % 2 == 0:
        p.error(f"--block must be a positive odd integer, got {args.block}")
    return args


def _safe_key(key):
    """'total initialization' -> 'total_initialization', for CSV field names."""
    return key.replace(" ", "_")


def find_flux_tally(sp):
    for t in sp.tallies.values():
        ftypes = {type(f) for f in t.filters}
        if openmc.MeshFilter in ftypes and "flux" in t.scores:
            return t
    raise RuntimeError("No mesh-filtered flux tally found")


def bin_ordered_centroids(mesh):
    """
    Centroids in MeshFilter BIN order (x fastest), not the z-fastest order that
    mesh.centroids.reshape(-1, 3) produces.
    """
    c = mesh.centroids                      # (nx, ny, nz, 3)
    return c.transpose(2, 1, 0, 3).reshape(-1, 3)


def flat_to_ijk(flat, nx, ny):
    """Decompose an x-fastest flat bin index into (ix, iy, iz)."""
    ix = flat % nx
    rem = flat // nx
    iy = rem % ny
    iz = rem // ny
    return ix, iy, iz


def ijk_to_flat(ix, iy, iz, nx, ny):
    """Compose an x-fastest flat bin index from (ix, iy, iz)."""
    return ix + nx * (iy + ny * iz)


def block_indices(centre_flat, mesh, block):
    """
    Flat bin indices of the cubic block of edge length `block` centred on
    `centre_flat`, clipped at the mesh boundary.

    Returns (indices, n_requested, n_kept) so truncation at a domain edge is
    visible rather than silent.
    """
    nx, ny, nz = [int(v) for v in mesh.dimension]
    cx, cy, cz = flat_to_ijk(centre_flat, nx, ny)
    h = block // 2

    idx = []
    for iz in range(cz - h, cz + h + 1):
        if not (0 <= iz < nz):
            continue
        for iy in range(cy - h, cy + h + 1):
            if not (0 <= iy < ny):
                continue
            for ix in range(cx - h, cx + h + 1):
                if not (0 <= ix < nx):
                    continue
                idx.append(ijk_to_flat(ix, iy, iz, nx, ny))

    return np.array(idx, dtype=int), block ** 3, len(idx)


def discover(results_root, baseline_path):
    all_paths = {}
    for sp_path in sorted(glob.glob(os.path.join(results_root, "**", "statepoint.200.h5"),
                                    recursive=True)):
        label = os.path.relpath(os.path.dirname(sp_path), results_root)
        all_paths[label] = sp_path

    if baseline_path is not None:
        bp = baseline_path
        if os.path.isdir(bp):
            bp = os.path.join(bp, "statepoint.200.h5")
        if not os.path.isfile(bp):
            raise RuntimeError(f"--baseline_path does not resolve to a statepoint: {bp}")
        # Drop any auto-discovered entry that resolves to the same file, so the
        # baseline is not also reported against itself under a second label.
        real_bp = os.path.realpath(bp)
        all_paths = {k: v for k, v in all_paths.items() if os.path.realpath(v) != real_bp}
        all_paths[BASELINE_LABEL] = bp

    # Keep only the baseline and the autobound runs
    kept = {label: p for label, p in all_paths.items()
            if label == BASELINE_LABEL or label.startswith(KEPT_PREFIX)}

    print("Discovered statepoints:")
    for label, p in all_paths.items():
        flag = "" if label in kept else "  [excluded: not baseline or autobound/*]"
        print(f"  {label}: {p}{flag}")

    if BASELINE_LABEL not in kept:
        raise RuntimeError(
            f"Baseline label '{BASELINE_LABEL}' not found among discovered statepoints "
            f"-- check the printed list above, fix BASELINE_LABEL, or pass --baseline_path")
    return kept


def load(paths, block):
    results = {}
    for label, path in paths.items():
        with openmc.StatePoint(path) as sp:
            tally = find_flux_tally(sp)
            mesh = next(f for f in tally.filters if isinstance(f, openmc.MeshFilter)).mesh
            runtimes = dict(sp.runtime)

            mean = tally.get_reshaped_data(value='mean')
            sd = tally.get_reshaped_data(value='std_dev')

            centroids = bin_ordered_centroids(mesh)      # x-fastest, matches tally bins
            assert centroids.shape[0] == mean.shape[0], "centroid/mesh-bin count mismatch"

            d = np.linalg.norm(centroids - DETECTOR, axis=1)
            flat_idx = int(np.argmin(d))

            voxel_volume = np.prod(
                (np.array(mesh.upper_right) - np.array(mesh.lower_left))
                / np.array(mesh.dimension))

            idx, n_req, n_kept = block_indices(flat_idx, mesh, block)

            centre_flux = mean[flat_idx, :, 0, 0]
            vals = mean[idx, :, 0, 0]                   # (n_kept, n_groups)
            sds = sd[idx, :, 0, 0]

            group_flux = vals.mean(axis=0)
            # Independent and fully correlated limits (see module docstring)
            sd_indep = np.sqrt((sds ** 2).sum(axis=0)) / n_kept
            sd_corr = sds.sum(axis=0) / n_kept

            runtime_str = ", ".join(f"{k}={v:.1f}s" for k, v in sorted(runtimes.items()))
            print(f"{label}: centroid={centroids[flat_idx]}, dist={d[flat_idx]:.3f}cm, "
                  f"voxel_volume={voxel_volume:.3f}cm^3")
            print(f"  runtime: {runtime_str}")
            if block > 1:
                if n_kept != n_req:
                    print(f"  -> block {block}^3: {n_kept}/{n_req} voxels "
                          f"(TRUNCATED at mesh boundary -- blocks differ between runs "
                          f"if their meshes differ; check before comparing)")
                else:
                    print(f"  -> block {block}^3: {n_kept} voxels, "
                          f"{n_kept * voxel_volume:.1f} cm^3 total")
                with np.errstate(divide='ignore', invalid='ignore'):
                    spread = vals.max(axis=0) / vals.min(axis=0)
                    shift = group_flux / centre_flux
                span = block * (voxel_volume ** (1.0 / 3.0))
                print(f"     block span {span:.1f} cm; "
                      f"max/min across block per group = "
                      f"[{', '.join(f'{s:.2f}' for s in spread)}]")
                print(f"     block-mean / centre-voxel per group = "
                      f"[{', '.join(f'{s:+.1%}' for s in shift - 1.0)}]  "
                      f"(spatial smearing, not statistics)")

            if label in NEEDS_VOXEL_CORRECTION:
                group_flux = group_flux / voxel_volume
                sd_indep = sd_indep / voxel_volume
                sd_corr = sd_corr / voxel_volume
                print(f"  -> divided by voxel_volume ({voxel_volume:.3f} cm^3) "
                      f"to match volume-normalized units")

            results[label] = dict(
                group=group_flux,
                sd_indep=sd_indep,
                sd_corr=sd_corr,
                total=group_flux.sum(),
                total_sd_indep=np.sqrt((sd_indep ** 2).sum()),
                total_sd_corr=np.sqrt((sd_corr ** 2).sum()),
                n_voxels=n_kept,
                mesh=mesh,
                runtimes=runtimes,
            )
    return results


def sigma_range(diff, a_lo, a_hi, b_lo, b_hi):
    """
    Significance of a difference, as a range implied by the two uncertainty limits.
    Returns (n_sigma_conservative, n_sigma_optimistic).
    """
    s_hi = np.sqrt(a_hi ** 2 + b_hi ** 2)   # conservative sigma -> smaller n_sigma
    s_lo = np.sqrt(a_lo ** 2 + b_lo ** 2)   # optimistic sigma  -> larger n_sigma
    with np.errstate(divide='ignore', invalid='ignore'):
        return abs(diff) / s_hi, abs(diff) / s_lo


def report(results, a_label, b_label, block):
    a, b = results[a_label], results[b_label]
    print(f"\n=== {a_label}  vs  {b_label} ===")
    for g in range(len(a["group"])):
        err = 100.0 * (a["group"][g] - b["group"][g]) / b["group"][g]
        n_cons, n_opt = sigma_range(a["group"][g] - b["group"][g],
                                    a["sd_indep"][g], a["sd_corr"][g],
                                    b["sd_indep"][g], b["sd_corr"][g])
        if block == 1:
            sig = f"{n_cons:.1f} sigma"
            unc_a = f"+/- {a['sd_indep'][g]:.2e}"
            unc_b = f"+/- {b['sd_indep'][g]:.2e}"
        else:
            sig = f"{n_cons:.1f}-{n_opt:.1f} sigma"
            unc_a = f"+/- {a['sd_corr'][g]:.2e}..{a['sd_indep'][g]:.2e}"
            unc_b = f"+/- {b['sd_corr'][g]:.2e}..{b['sd_indep'][g]:.2e}"
        print(f"  g{g+1}: a={a['group'][g]:.5e} {unc_a}   "
              f"b={b['group'][g]:.5e} {unc_b}   "
              f"rel.err(a vs b)={err:+.2f}%  [{sig}]")

    total_err = 100.0 * (a["total"] - b["total"]) / b["total"]
    n_cons, n_opt = sigma_range(a["total"] - b["total"],
                                a["total_sd_indep"], a["total_sd_corr"],
                                b["total_sd_indep"], b["total_sd_corr"])
    sig = f"{n_cons:.1f} sigma" if block == 1 else f"{n_cons:.1f}-{n_opt:.1f} sigma"
    print(f"  Total: a={a['total']:.5e}  b={b['total']:.5e}  "
          f"rel.err(a vs b)={total_err:+.2f}%  [{sig}]")

    print(f"  Runtime (a=cut, b=baseline, speedup=b/a):")
    all_keys = sorted(set(a["runtimes"]) | set(b["runtimes"]))
    for key in all_keys:
        a_t = a["runtimes"].get(key)
        b_t = b["runtimes"].get(key)
        spd = (b_t / a_t) if (b_t is not None and a_t) else float("nan")
        a_str = f"{a_t:8.3f}s" if a_t is not None else "     n/a"
        b_str = f"{b_t:8.3f}s" if b_t is not None else "     n/a"
        print(f"    {key:24s} a={a_str}  b={b_str}  speedup={spd:5.2f}x")


def label_to_pipeline_threshold_p(label):
    """
    'autobound/cut_min0.0001/forward' -> ('autobound', 'cut_min0.0001', '1e-2')
    'baseline/forward'                -> ('baseline', '', '0')

    Unknown thresholds come back as ''.
    """
    if label == BASELINE_LABEL:
        return "baseline", "", "0"
    parts = label.split("/")
    pipeline = parts[0]
    threshold_str = parts[1] if len(parts) > 1 else ""
    m = re.search(r"min(0\.0*1)\b", label)
    p = THRESHOLD_P.get(m.group(1), "") if m else ""
    return pipeline, threshold_str, p


def write_csv(results, path):
    """Per-run group flux + both uncertainty bounds + full runtime breakdown,
    one row per kept label."""
    n_groups = len(next(iter(results.values()))["group"])
    all_runtime_keys = sorted(set().union(*(r["runtimes"].keys() for r in results.values())))
    fieldnames = (["label", "pipeline", "threshold", "p", "n_voxels"]
                  + [f"runtime_{_safe_key(k)}" for k in all_runtime_keys]
                  + [f"g{g+1}_mean" for g in range(n_groups)]
                  + [f"g{g+1}_sd_corr" for g in range(n_groups)]
                  + [f"g{g+1}_sd_indep" for g in range(n_groups)]
                  + ["total_mean", "total_sd_corr", "total_sd_indep"])
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for label, r in results.items():
            pipeline, threshold_str, p = label_to_pipeline_threshold_p(label)
            row = {"label": label, "pipeline": pipeline, "threshold": threshold_str,
                   "p": p, "n_voxels": r["n_voxels"],
                   "total_mean": r["total"], "total_sd_corr": r["total_sd_corr"],
                   "total_sd_indep": r["total_sd_indep"]}
            for k in all_runtime_keys:
                row[f"runtime_{_safe_key(k)}"] = r["runtimes"].get(k)
            for g in range(n_groups):
                row[f"g{g+1}_mean"] = r["group"][g]
                row[f"g{g+1}_sd_corr"] = r["sd_corr"][g]
                row[f"g{g+1}_sd_indep"] = r["sd_indep"][g]
            writer.writerow(row)
    print(f"wrote {path}")


def _by_p(results):
    out = {}
    for label, r in results.items():
        _, _, p = label_to_pipeline_threshold_p(label)
        out[p] = r
    return out


def write_flux_csv(results, path):
    """One row per threshold (Original, then increasing p) with the group flux means."""
    by_p = _by_p(results)
    order = [("Original", "0"), ("1e-4", "1e-4"), ("1e-3", "1e-3"), ("1e-2", "1e-2"), ("1e-1", "1e-1")]

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["threshold", "p", "g1", "g2", "g3", "g4", "total"])
        for display_label, p in order:
            if p not in by_p:
                print(f"  [flux_csv] skipping {display_label} (p={p}) -- not discovered/kept")
                continue
            r = by_p[p]
            writer.writerow([display_label, p, *r["group"], r["total"]])
    print(f"wrote {path}")


def write_error_volume_csv(results, path):
    """Flux error % and solid volume change % per threshold, with runtime
    speedups and significance (conservative bound).
    """
    baseline = results[BASELINE_LABEL]
    by_p = {p: r for p, r in _by_p(results).items() if p != "0"}
    all_runtime_keys = sorted(set().union(*(r["runtimes"].keys() for r in results.values())))

    rows = []
    for p in ["1e-1", "1e-2", "1e-3", "1e-4"]:
        if p not in by_p:
            print(f"  [error_volume_csv] skipping p={p} -- not discovered/kept")
            continue
        r = by_p[p]
        flux_error_pct = 100.0 * (r["total"] - baseline["total"]) / baseline["total"]
        volume_change_pct = (100.0 * (SOLID_VOLUME_M3[p] - BASELINE_SOLID_VOLUME_M3)
                              / BASELINE_SOLID_VOLUME_M3)
        n_cons, n_opt = sigma_range(r["total"] - baseline["total"],
                                    r["total_sd_indep"], r["total_sd_corr"],
                                    baseline["total_sd_indep"], baseline["total_sd_corr"])
        row = {"p": p, "flux_error_pct": round(flux_error_pct, 1),
               "volume_change_pct": round(volume_change_pct, 1),
               "n_sigma_conservative": round(n_cons, 1)}
        for k in all_runtime_keys:
            b_t = baseline["runtimes"].get(k)
            c_t = r["runtimes"].get(k)
            spd = (b_t / c_t) if (b_t is not None and c_t) else float("nan")
            row[f"runtime_speedup_{_safe_key(k)}"] = round(spd, 2) if spd == spd else spd
        rows.append(row)

    fieldnames = (["p", "flux_error_pct", "volume_change_pct"]
                  + [f"runtime_speedup_{_safe_key(k)}" for k in all_runtime_keys]
                  + ["n_sigma_conservative"])
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")

    print(f"\n{'p':<6}{'flux_error_pct':>16}{'volume_change_pct':>20}{'n_sigma':>10}   published (err/vol)")
    for row in rows:
        pub = PUBLISHED_ERROR_VOLUME.get(row["p"])
        pub_str = f"{pub[0]:+.1f}% / {pub[1]:.1f}%" if pub else "n/a"
        flag = "" if row["n_sigma_conservative"] >= 3 else "  <-- NOT clearly resolved from noise"
        print(f"{row['p']:<6}{row['flux_error_pct']:>16}{row['volume_change_pct']:>20}"
              f"{row['n_sigma_conservative']:>10}   {pub_str}{flag}")
        for k in all_runtime_keys:
            skey = _safe_key(k)
            spd = row[f"runtime_speedup_{skey}"]
            spd_str = f"{spd:.2f}x" if spd == spd else "n/a"
            print(f"       {k:24s} speedup={spd_str}")


def make_plot(results, path, show_total=True):
    """Forward flux at the detector by energy group vs threshold (log y-axis)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(PLOT_RCPARAMS)

    by_p = _by_p(results)
    order = [("Original", "0"), ("1e-4", "1e-4"), ("1e-3", "1e-3"),
             ("1e-2", "1e-2"), ("1e-1", "1e-1")]
    order = [(lbl, p) for lbl, p in order if p in by_p]
    if len(order) < 2:
        print(f"  [plot] skipping -- only {len(order)} of 5 points available")
        return

    x_labels = [lbl for lbl, _ in order]
    x = list(range(len(order)))
    n_groups = len(next(iter(results.values()))["group"])

    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    for g in range(n_groups):
        ys = [by_p[p]["group"][g] for _, p in order]
        label = GROUP_LABELS[g] if g < len(GROUP_LABELS) else f"g{g + 1}"
        ax.plot(x, ys, marker="o", color=GROUP_COLORS[g % len(GROUP_COLORS)],
                label=label)

    if show_total:
        ys_tot = [by_p[p]["total"] for _, p in order]
        ax.plot(x, ys_tot, marker="s", color="black", linestyle="--",
                label="Total")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("$p$")
    # Centre the y label on the axes, above the legend
    ax.set_ylabel("Forward flux at detector position\n"
                  f"[{FLUX_UNIT_LABEL}]",
                  y=0.35)
    ax.grid(True, which="both", alpha=0.3)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(len(labels), 3), framealpha=0.9)
    fig.tight_layout(rect=[0, 0.20, 1, 1])

    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main():
    args = parse_args()
    paths = discover(args.results_root, args.baseline_path)
    results = load(paths, args.block)

    if args.block > 1:
        print(f"\n[note] block averaging over {args.block}^3 voxels is ON. Uncertainties "
              f"are printed as a RANGE:")
        print(f"       left  = fully-correlated limit (conservative, no error reduction)")
        print(f"       right = independent limit (optimistic, quadrature/N)")
        print(f"       The statepoint holds no cross-bin covariance, so the true value "
              f"lies between them and cannot be pinned down from these files.")
        print(f"       The conservative figure is used for significance.")

    for label in paths:
        if label != BASELINE_LABEL:
            report(results, label, BASELINE_LABEL, args.block)

    if args.csv:
        write_csv(results, args.csv)
    if args.flux_csv:
        write_flux_csv(results, args.flux_csv)
    if args.error_volume_csv:
        write_error_volume_csv(results, args.error_volume_csv)
    if args.plot:
        make_plot(results, args.plot, show_total=not args.no_plot_total)


if __name__ == "__main__":
    main()