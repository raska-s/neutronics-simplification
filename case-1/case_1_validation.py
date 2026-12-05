"""
case_1_validation.py
=====================
Case 1 (Kobayashi Problem 3), step 3: forward runs on each cut geometry.

Two modes, selected by --by_energy (must match the mode case1_cutting.py
was run in, since it reads that script's JSON output):

Default: 12 cases (4 positions x 3 thresholds), from cut_geometry_params.json.
--by_energy: 48 cases (4 positions x 4 groups x 3 thresholds), from
cut_geometry_params_energy.json.

Output: statepoints only, written under <outdir>/<pos_tag>/<threshold_tag>/
(total mode) or <outdir>/<pos_tag>/<group_tag>/<threshold_tag>/ (energy
mode).

Usage:
    python case_1_validation.py --run --batches 40 --inactive 10
    python case_1_validation.py --run --batches 40 --inactive 10 --by_energy
"""
import argparse
import json
import os
import sys

import kobayashi_common as kc


def parse_args():
    p = argparse.ArgumentParser(
        description="Case 1 (Kobayashi) — forward-only re-runs on cut geometry",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--cutting_outdir", type=str, default=None,
                   help="Output dir from case1_cutting.py. Default: "
                        "results_case1_cutting, or results_case1_cutting_energy "
                        "if --by_energy")
    p.add_argument("--particles", type=int, default=100000,
                   help="Rays per batch")
    p.add_argument("--batches", type=int, default=10)
    p.add_argument("--inactive", type=int, default=5)
    p.add_argument("--mgxs_particles", type=int, default=kc.MGXS_PARTICLES_DEFAULT)
    p.add_argument("--distance_inactive", type=float,
                   default=kc.DISTANCE_INACTIVE_DEFAULT,
                   help="Ray tracking length (cm) for inactive batches")
    p.add_argument("--distance_active", type=float,
                   default=kc.DISTANCE_ACTIVE_DEFAULT,
                   help="Ray tracking length (cm) for active batches")
    p.add_argument("--outdir", type=str, default=None,
                   help="Default: results_case1_validation, or "
                        "results_case1_validation_energy if --by_energy")
    p.add_argument("--by_energy", action="store_true", default=False,
                   help="Energy-resolved mode: validate the 48 per-group "
                        "cut geometries instead of the default 12 "
                        "total-field ones")
    p.add_argument("--run", action="store_true", default=False)
    args = p.parse_args()
    if args.cutting_outdir is None:
        args.cutting_outdir = "results_case1_cutting_energy" if args.by_energy \
            else "results_case1_cutting"
    if args.outdir is None:
        args.outdir = "results_case1_validation_energy" if args.by_energy \
            else "results_case1_validation"
    return args


def load_cut_params(cutting_outdir, by_energy):
    fname = "cut_geometry_params_energy.json" if by_energy else "cut_geometry_params.json"
    json_path = os.path.join(cutting_outdir, fname)
    with open(json_path) as f:
        return json.load(f)


def run_validation_case(args, position, pct, bbox, group=None):
    pos_tag = kc.pos_tag(position)
    thr_tag = kc.pct_tag(pct)
    if group is None:
        run_dir = os.path.join(args.outdir, pos_tag, thr_tag)
        label = f"position {position}, threshold {pct}%"
    else:
        run_dir = os.path.join(args.outdir, pos_tag, kc.group_tag(group), thr_tag)
        label = (f"position {position}, group {group} "
                 f"({kc.group_energy_label(group)}), threshold {pct}%")
    os.makedirs(run_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"VALIDATION FORWARD RUN — {label}")
    print(f"  bbox = {bbox}")
    print("=" * 60)

    model, source_cell, all_cells, mesh = kc.build_base_model(
        cut_bbox=tuple(bbox),
        particles=args.particles,
        batches=args.batches,
        inactive=args.inactive,
        mgxs_particles=args.mgxs_particles,
        distance_inactive=args.distance_inactive,
        distance_active=args.distance_active,
        warn_source_cut=True,
    )

    sp_path = model.run(cwd=run_dir)
    print(f"  Validation statepoint: {sp_path}")
    return sp_path


def main():
    args = parse_args()

    mode_str = "ENERGY-RESOLVED (per group)" if args.by_energy else "TOTAL FIELD"
    print("=" * 60)
    print(f"CASE 1 (KOBAYASHI) — VALIDATION: forward-only re-runs on cut geometry [{mode_str}]")
    print("=" * 60)

    cut_params = load_cut_params(args.cutting_outdir, args.by_energy)
    if args.by_energy:
        n_cases = len(kc.ADJOINT_POSITIONS) * kc.N_GROUPS * len(kc.THRESHOLDS_PCT)
        print(f"  Positions  : {kc.ADJOINT_POSITIONS}")
        print(f"  Groups     : {list(range(1, kc.N_GROUPS + 1))}")
        print(f"  Thresholds : {kc.THRESHOLDS_PCT}")
    else:
        n_cases = len(kc.ADJOINT_POSITIONS) * len(kc.THRESHOLDS_PCT)
        print(f"  Positions  : {kc.ADJOINT_POSITIONS}")
        print(f"  Thresholds : {kc.THRESHOLDS_PCT}")
    print(f"  Total cases: {n_cases}")
    print(f"  Particles/batches : {args.particles} / {args.batches} "
          f"({args.inactive} inactive)")
    print(f"  Ray distances      : {args.distance_inactive} cm inactive / "
          f"{args.distance_active} cm active")
    print("=" * 60)

    if not args.run:
        print("\nDry run. Pass --run to execute.")
        sys.exit(0)

    os.makedirs(args.outdir, exist_ok=True)

    for position in kc.ADJOINT_POSITIONS:
        pos_tag = kc.pos_tag(position)

        if args.by_energy:
            groups_data = cut_params[pos_tag]["groups"]
            for g in range(1, kc.N_GROUPS + 1):
                thresholds = groups_data[str(g)]["thresholds"]
                for pct in kc.THRESHOLDS_PCT:
                    entry = thresholds[f"{pct:g}"]
                    bbox = entry["bbox"]
                    if bbox is None:
                        print(f"  SKIPPING position {position}, group {g}, "
                              f"threshold {pct}% — no bbox found (empty mask)")
                        continue
                    run_validation_case(args, position, pct, bbox, group=g)
        else:
            thresholds = cut_params[pos_tag]["thresholds"]
            for pct in kc.THRESHOLDS_PCT:
                entry = thresholds[f"{pct:g}"]
                bbox = entry["bbox"]
                if bbox is None:
                    print(f"  SKIPPING position {position}, threshold {pct}% — "
                          f"no bbox found (empty mask in cutting step)")
                    continue
                run_validation_case(args, position, pct, bbox)

    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
