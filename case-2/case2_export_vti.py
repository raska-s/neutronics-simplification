"""
Case 2 (two-storey building): write the contributon field to VTK (.vti)
=======================================================================
Takes one room's forward and adjoint statepoints and writes the total
contributon field (normalised to its maximum, array "contributon_normalized")
plus per-group fields.

Usage
-----
  python case2_export_vti.py \
      --fwd results/base/forward/statepoint.200.h5 \
      --adj results/base/adjoint/air_1_bedroom2/statepoint.200.h5 \
      --out results/base/plots/bedroom2
"""
import openmc
import numpy as np
import os
import argparse


def load_flux(sp_path):
    """Load mesh flux tally, reshape to 3D (nx, ny, nz) total array plus a
    4D (nx, ny, nz, n_groups) per-group array."""
    sp = openmc.StatePoint(sp_path)
    tally = list(sp.tallies.values())[0]
    mesh_filter = tally.filters[0]
    mesh = mesh_filter.mesh
    nx = int(mesh.dimension[0])
    ny = int(mesh.dimension[1])
    nz = int(mesh.dimension[2])

    d = tally.get_reshaped_data(value="mean")
    if len(d.shape) == 4 and d.shape[1] > 1:
        n_groups = d.shape[1]
        per_group = d[:, :, 0, 0].reshape((nx, ny, nz, n_groups), order='F')
        total = per_group.sum(axis=3)
    else:
        total = d.flatten().reshape(nx, ny, nz, order='F')
        per_group = total[..., np.newaxis]

    return total, per_group, mesh


def write_vti_ascii(filename, arrays, nx, ny, nz, origin, spacing):
    """Write VTI file with ASCII CellData arrays."""
    with open(filename, 'w') as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">\n')
        f.write(f'  <ImageData WholeExtent="0 {nx} 0 {ny} 0 {nz}" '
                f'Origin="{origin[0]} {origin[1]} {origin[2]}" '
                f'Spacing="{spacing[0]} {spacing[1]} {spacing[2]}">\n')
        f.write(f'    <Piece Extent="0 {nx} 0 {ny} 0 {nz}">\n')
        f.write('      <CellData>\n')

        for name, arr in arrays.items():
            flat = arr.flatten(order='F')
            f.write(f'        <DataArray type="Float64" Name="{name}" '
                    f'NumberOfComponents="1" format="ascii">\n')
            for i in range(0, len(flat), 6):
                chunk = flat[i:i + 6]
                line = ' '.join(f'{v:.6e}' for v in chunk)
                f.write(f'          {line}\n')
            f.write('        </DataArray>\n')

        f.write('      </CellData>\n')
        f.write('    </Piece>\n')
        f.write('  </ImageData>\n')
        f.write('</VTKFile>\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export Case 2 contributon flux to VTK (.vti) — total + per-group",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--fwd", required=True)
    parser.add_argument("--adj", required=True)
    parser.add_argument("--out", required=True, help="Output directory for VTI and .npy files")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    print("Loading forward flux...")
    fwd_total, fwd_g, mesh = load_flux(args.fwd)
    nx, ny, nz = fwd_total.shape
    n_groups = fwd_g.shape[3]
    print(f"  Shape: {fwd_total.shape}, groups: {n_groups}, range: {fwd_total.min():.4e} to {fwd_total.max():.4e}")

    print("Loading adjoint flux...")
    adj_total, adj_g, _ = load_flux(args.adj)
    print(f"  Shape: {adj_total.shape}, range: {adj_total.min():.4e} to {adj_total.max():.4e}")

    print("Computing contributon flux (total field)...")
    contrib = np.abs(fwd_total) * np.abs(adj_total)
    contrib_max = contrib.max()
    contrib_normalized = contrib / contrib_max if contrib_max > 0 else contrib
    print(f"  Range: {contrib.min():.4e} to {contrib.max():.4e}")

    contrib_norm_log = np.log10(np.where(contrib_normalized > 1e-10, contrib_normalized, 1e-30))
    fwd_log = np.log10(np.where(fwd_total > 0, fwd_total, 1e-30))
    adj_log = np.log10(np.where(adj_total > 0, adj_total, 1e-30))
    contrib_log = np.log10(np.where(contrib > 0, contrib, 1e-30))

    arrays = {
        "forward_flux": fwd_total,
        "adjoint_flux": adj_total,
        "contributon_flux": contrib,
        "contributon_normalized": contrib_normalized,  # <- what case2_cutting.py reads by default
        "forward_flux_log10": fwd_log,
        "adjoint_flux_log10": adj_log,
        "contributon_flux_log10": contrib_log,
        "contributon_normalized_log10": contrib_norm_log,
    }

    print("Computing per-group contributon fields...")
    contrib_g = np.abs(fwd_g) * np.abs(adj_g)
    for g in range(n_groups):
        cg = contrib_g[..., g]
        cg_max = cg.max()
        arrays[f"contributon_normalized_g{g+1}"] = cg / cg_max if cg_max > 0 else cg

    # mesh spacing — scale by 10 to convert cm (OpenMC) to mm (STEP/CAD units)
    origin = (float(mesh.lower_left[0]) * 10, float(mesh.lower_left[1]) * 10, float(mesh.lower_left[2]) * 10)
    dx = (float(mesh.upper_right[0]) - float(mesh.lower_left[0])) / nx * 10
    dy = (float(mesh.upper_right[1]) - float(mesh.lower_left[1])) / ny * 10
    dz = (float(mesh.upper_right[2]) - float(mesh.lower_left[2])) / nz * 10
    spacing = (dx, dy, dz)

    print(f"\n  Mesh: {nx}x{ny}x{nz}, origin: {origin}, spacing: {spacing}")

    out_path = os.path.join(out_dir, "contributon.vti")
    print("Writing VTI file...")
    write_vti_ascii(out_path, arrays, nx, ny, nz, origin, spacing)
    file_size = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  Saved: {out_path} ({file_size:.1f} MB)")

    np.save(os.path.join(out_dir, "forward_total.npy"), fwd_total)
    np.save(os.path.join(out_dir, "adjoint_total.npy"), adj_total)
    np.save(os.path.join(out_dir, "contrib_total.npy"), contrib)
    np.save(os.path.join(out_dir, "forward_by_group.npy"), fwd_g)
    np.save(os.path.join(out_dir, "adjoint_by_group.npy"), adj_g)
    np.save(os.path.join(out_dir, "contrib_by_group.npy"), contrib_g)
    print(f"  Saved .npy files to {out_dir}/")
