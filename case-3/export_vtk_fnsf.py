"""
Case 3 (ST-FNSF): write the forward, adjoint and contributon fields to VTK (.vti)
================================================================================
Writes the group-summed and per-group fields, each raw and normalised to [0, 1],
as binary appended cell data. The contributon arrays are "contributon_flux" and
"contributon_flux_normalized"; get_cut_geom_combined.py reads the latter.

Usage:
    python export_vtk_fnsf.py --fwd results/base/forward/statepoint.200.h5 \
                              --adj results/base/adjoint/statepoint.200.h5 \
                              --out results/base/plots
"""
import openmc
import numpy as np
import os
import struct
import argparse


# ============================================================
# LOAD
# ============================================================
def load_flux(sp_path):
    """Load a mesh (+ optional energy) flux tally from a statepoint.

    Returns
    -------
    flux        : ndarray, shape (nx, ny, nz, n_groups)
                  n_groups == 1 if the tally has no EnergyFilter.
    mesh        : the openmc mesh object used by the tally
    group_edges : list of energy bin edges (eV), or None if no EnergyFilter
    """
    sp    = openmc.StatePoint(sp_path)
    tally = list(sp.tallies.values())[0]
    mesh_filter = next(f for f in tally.filters if isinstance(f, openmc.MeshFilter))
    mesh = mesh_filter.mesh
    nx, ny, nz = [int(v) for v in mesh.dimension]
    energy_filter = next(
        (f for f in tally.filters if isinstance(f, openmc.EnergyFilter)), None
    )
    group_edges = list(energy_filter.values) if energy_filter is not None else None
    n_groups = (len(group_edges) - 1) if group_edges is not None else 1
    mesh_axis   = tally.filters.index(mesh_filter)
    energy_axis = tally.filters.index(energy_filter) if energy_filter is not None else None
    n_filter_axes = len(tally.filters)
    d = tally.get_reshaped_data(value="mean")  # (filter axes..., nuclide, score)
    # Mesh axis first, then energy; remaining axes are size 1
    lead = [mesh_axis] + ([energy_axis] if energy_axis is not None else [])
    trail = [i for i in range(n_filter_axes) if i not in lead]
    full_order = lead + trail + list(range(n_filter_axes, d.ndim))
    d = np.transpose(d, full_order)
    if energy_axis is not None:
        d = d.reshape(d.shape[0], d.shape[1], -1)[:, :, 0]   # (mesh_bins, n_groups)
    else:
        d = d.reshape(d.shape[0], -1)[:, :1]                 # (mesh_bins, 1)
    flux = d.reshape((nx, ny, nz, n_groups), order='C')
    return flux, mesh, group_edges


def group_label(g, group_edges):
    """Human-readable suffix for group g, e.g. 'g1_1.0e+05-1.0e+06eV'."""
    if group_edges is None:
        return "g0"
    lo, hi = group_edges[g], group_edges[g + 1]
    return f"g{g}_{lo:.1e}-{hi:.1e}eV"


# ============================================================
# VTI WRITER (appended binary)
# ============================================================
def write_vti(filename, arrays, nx, ny, nz, origin, spacing, dtype=np.float64):
    """Write VTK ImageData (.vti) with binary appended CellData.

    Each array is serialized with a single ndarray.tobytes() call
    (prefixed by a UInt32 byte-count, per the VTK appended-data spec)
    instead of formatting values one at a time.
    """
    vtk_type = "Float32" if dtype == np.float32 else "Float64"
    names = list(arrays.keys())
    flat_arrays = [np.ascontiguousarray(arrays[n], dtype=dtype).flatten(order='C')
                   for n in names]

    header = []
    header.append('<?xml version="1.0"?>\n')
    header.append('<VTKFile type="ImageData" version="0.1" '
                   'byte_order="LittleEndian" header_type="UInt32">\n')
    header.append(f'  <ImageData WholeExtent="0 {nx} 0 {ny} 0 {nz}" '
                   f'Origin="{origin[0]} {origin[1]} {origin[2]}" '
                   f'Spacing="{spacing[0]} {spacing[1]} {spacing[2]}">\n')
    header.append(f'    <Piece Extent="0 {nx} 0 {ny} 0 {nz}">\n')
    header.append('      <CellData>\n')

    offset = 0
    for name, arr in zip(names, flat_arrays):
        header.append(f'        <DataArray type="{vtk_type}" Name="{name}" '
                       f'NumberOfComponents="1" format="appended" offset="{offset}"/>\n')
        offset += 4 + arr.nbytes  # 4-byte length prefix + raw data

    header.append('      </CellData>\n')
    header.append('    </Piece>\n')
    header.append('  </ImageData>\n')
    header.append('  <AppendedData encoding="raw">\n_')

    with open(filename, 'wb') as f:
        f.write(''.join(header).encode('ascii'))
        for arr in flat_arrays:
            f.write(struct.pack('<I', arr.nbytes))
            f.write(arr.tobytes())
        f.write(b'\n  </AppendedData>\n</VTKFile>\n')


# ============================================================
# ARRAY BUILDERS
# ============================================================
def add_flux_arrays(arrays, prefix, flux, group_edges, per_group):
    """flux: (nx,ny,nz,n_groups). Adds '<prefix>' (summed total) plus its
    normalized variant, and optionally per-group raw/normalized variants.
    Normalization is true min-max: normalized array always spans exactly
    [0, 1] (or is all-zero if the array is constant), regardless of sign
    or scale of the raw data."""
    def minmax_norm(arr):
        amin, amax = arr.min(), arr.max()
        if amax > amin:
            return (arr - amin) / (amax - amin)
        return np.zeros_like(arr)

    n_groups = flux.shape[3]
    total = flux.sum(axis=3)
    total_norm = minmax_norm(total)
    arrays[f"{prefix}"]              = total
    arrays[f"{prefix}_normalized"]   = total_norm
    if per_group and n_groups > 1:
        for g in range(n_groups):
            fg = flux[..., g]
            fg_norm = minmax_norm(fg)
            label = group_label(g, group_edges)
            arrays[f"{prefix}_{label}"]            = fg
            arrays[f"{prefix}_{label}_normalized"] = fg_norm
    return total

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export flux to VTI for ParaView",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--fwd", default=None,   help="Forward statepoint .h5 (optional)")
    parser.add_argument("--adj", default=None,   help="Adjoint statepoint .h5 (optional)")
    parser.add_argument("--out", default=None,   help="Output directory")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Coordinate scale factor (e.g. 10 to convert cm->mm)")
    parser.add_argument("--total-only", action="store_true", default=False,
                        help="Only write the group-summed fields")
    parser.add_argument("--precision", type=int, choices=[32, 64], default=64,
                        help="Float precision of the .vti arrays")
    args = parser.parse_args()

    if args.fwd is None and args.adj is None:
        parser.error("at least one of --fwd or --adj is required")

    per_group = not args.total_only
    dtype = np.float32 if args.precision == 32 else np.float64
    ref_path = args.fwd or args.adj
    out_dir = args.out or os.path.join(os.path.dirname(ref_path), "..", "plots")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    arrays = {}
    mesh = None
    fwd = fwd_total = None
    adj = adj_total = None

    # -- Forward (optional) --
    if args.fwd:
        print("Loading forward flux...")
        fwd, mesh, group_edges = load_flux(args.fwd)
        nx, ny, nz, n_groups = fwd.shape
        print(f"  Shape       : {fwd.shape}  (n_groups={n_groups})")
        if group_edges is not None:
            print(f"  Group edges : {group_edges}")
        print(f"  Range (sum) : {fwd.sum(axis=3).min():.4e}  ->  {fwd.sum(axis=3).max():.4e}")
        fwd_total = add_flux_arrays(arrays, "forward_flux", fwd, group_edges, per_group)

    # -- Adjoint (optional) --
    if args.adj:
        print("Loading adjoint flux...")
        adj, adj_mesh, adj_group_edges = load_flux(args.adj)
        print(f"  Shape       : {adj.shape}")
        print(f"  Range (sum) : {adj.sum(axis=3).min():.4e}  ->  {adj.sum(axis=3).max():.4e}")
        adj_total = add_flux_arrays(arrays, "adjoint_flux", adj, adj_group_edges, per_group)
        if mesh is None:
            mesh = adj_mesh
            group_edges = adj_group_edges

    # -- Contributon (only if both given) --
    if args.fwd and args.adj:
        if adj.shape[3] != fwd.shape[3]:
            print(f"  WARNING: forward has {fwd.shape[3]} groups but adjoint has "
                  f"{adj.shape[3]} groups — contributon will use group-summed flux only.")
            contrib = np.abs(fwd_total) * np.abs(adj_total)
            cmax = contrib.max()
            contrib_norm = contrib / cmax if cmax > 0 else contrib
            arrays["contributon_flux"]       = contrib
            arrays["contributon_normalized"] = contrib_norm
        else:
            contrib = np.abs(fwd) * np.abs(adj)  # (nx,ny,nz,n_groups)
            add_flux_arrays(arrays, "contributon_flux", contrib, group_edges, per_group)
    elif args.adj and not args.fwd:
        print("  (No --fwd given — skipping contributon, writing adjoint flux only.)")

    nx, ny, nz = [int(v) for v in mesh.dimension]

    # Mesh geometry (cm, optionally scaled)
    s = args.scale
    origin  = tuple(float(mesh.lower_left[i])  * s for i in range(3))
    spacing = (
        (float(mesh.upper_right[0]) - float(mesh.lower_left[0])) / nx * s,
        (float(mesh.upper_right[1]) - float(mesh.lower_left[1])) / ny * s,
        (float(mesh.upper_right[2]) - float(mesh.lower_left[2])) / nz * s,
    )
    print(f"  Origin  : {origin}")
    print(f"  Spacing : {spacing}")

    # -- Write VTI --
    out_path = os.path.join(out_dir, "flux.vti")
    print(f"\nWriting {out_path} ...")
    write_vti(out_path, arrays, nx, ny, nz, origin, spacing, dtype=dtype)
    size_mb = os.path.getsize(out_path) / 1024**2
    print(f"  Done: {size_mb:.1f} MB")
    print(f"  Arrays ({len(arrays)}): {list(arrays.keys())}")