"""Print per-group relative-error statistics of the mesh flux tally for every
<run>/forward/statepoint.*.h5 under the current directory."""
import glob, numpy as np, openmc

for d in sorted(glob.glob("*/forward")):
    sp_files = glob.glob(f"{d}/statepoint.*.h5")
    if not sp_files:
        print(f"{d:32s}  no statepoint")
        continue

    with openmc.StatePoint(sp_files[0]) as sp:
        t  = sp.get_tally(name="mesh_flux")
        m  = t.mean.ravel()
        s  = t.std_dev.ravel()
        ng = 4
        m  = m.reshape(-1, ng)
        s  = s.reshape(-1, ng)

    print(f"\n{d}   voxels={m.shape[0]:,}")
    for g in range(ng):
        mg, sg = m[:, g], s[:, g]
        nz = mg > 0
        if not nz.any():
            print(f"  g{g}: all zero")
            continue
        re = sg[nz] / mg[nz]
        print(f"  g{g}: scored {nz.sum()/len(mg):6.1%}   "
              f"rel.err med {np.median(re):7.3f}  "
              f"p90 {np.percentile(re, 90):7.3f}   "
              f"frac<5% {(re < 0.05).mean():6.1%}  "
              f"frac<10% {(re < 0.10).mean():6.1%}")