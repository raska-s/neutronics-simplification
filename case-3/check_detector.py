"""Print the forward flux and runtimes at the Case 3 detector voxel for every
<run>/forward/statepoint.*.h5 under the current directory."""
import glob, numpy as np, openmc

DETECTOR = np.array([150.0, 49.0, 307.0])
BLOCK = 1          # odd; 3 averages 3x3x3

for d in sorted(glob.glob("*/forward")):
    sp_files = glob.glob(f"{d}/statepoint.*.h5")
    if not sp_files:
        print(f"{d:24s}  no statepoint"); continue
    with openmc.StatePoint(sp_files[0]) as sp:
        t = next(x for x in sp.tallies.values()
                 if any(isinstance(f, openmc.MeshFilter) for f in x.filters))
        mesh = next(f for f in t.filters if isinstance(f, openmc.MeshFilter)).mesh
        mean = t.get_reshaped_data(value='mean')[:, :, 0, 0]
        sd   = t.get_reshaped_data(value='std_dev')[:, :, 0, 0]
        runtime = dict(sp.runtime) if sp.runtime else {}
        n_particles = sp.n_particles
        n_batches = sp.n_batches

    cent = mesh.centroids.transpose(2, 1, 0, 3).reshape(-1, 3)   # x-fastest
    nx, ny, nz = [int(v) for v in mesh.dimension]
    c = int(np.argmin(np.linalg.norm(cent - DETECTOR, axis=1)))
    h = BLOCK // 2
    cx, cy, cz = c % nx, (c // nx) % ny, c // (nx * ny)
    idx = [ix + nx * (iy + ny * iz)
           for iz in range(cz - h, cz + h + 1) if 0 <= iz < nz
           for iy in range(cy - h, cy + h + 1) if 0 <= iy < ny
           for ix in range(cx - h, cx + h + 1) if 0 <= ix < nx]
    m = mean[idx].mean(axis=0)
    s_indep = np.sqrt((sd[idx] ** 2).sum(axis=0)) / len(idx)
    s_corr  = sd[idx].sum(axis=0) / len(idx)

    print(f"\n{d}   dist={np.linalg.norm(cent[c] - DETECTOR):.2f} cm  "
          f"voxels={len(idx)}")
    for g in range(len(m)):
        re_lo = s_indep[g] / m[g] if m[g] else np.nan
        re_hi = s_corr[g]  / m[g] if m[g] else np.nan
        print(f"  g{g+1}: {m[g]:.4e}   rel.err "
              + (f"{re_lo:6.2%}" if BLOCK == 1 else f"{re_lo:6.2%}..{re_hi:6.2%}"))
    tot = m.sum()
    print(f"  tot: {tot:.4e}   rel.err "
          f"{np.sqrt((s_indep**2).sum())/tot:6.2%}")

    # --- runtime ---
    if runtime:
        print(f"  runtime (n_particles={n_particles}, n_batches={n_batches}):")
        for k, v in runtime.items():
            print(f"    {k:35s} {v:10.2f} s")
        sim_key = next((k for k in runtime if 'simulation' in k.lower()), None)
        if sim_key:
            per_particle_us = runtime[sim_key] / (n_particles * n_batches) * 1e6
            print(f"    -> {per_particle_us:.3f} us/particle (simulation)")
    else:
        print("  runtime: empty dict — statepoint may not have timing recorded")