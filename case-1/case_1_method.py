"""
case_1_method.py
=================
Case 1 (Kobayashi Problem 3), step 1: base forward and adjoint runs.

Runs:
  * 1 base forward run  (physical 14.1 MeV source, source cell is void)
  * 4 base adjoint runs (point source at each Case 1 detector position,
                         PR #3717 local adjoint method)

Output: statepoints only, written under <outdir>/forward/ and
<outdir>/adjoint/<pos_tag>/.

Usage:
    python case_1_method.py --run --batches 40 --inactive 10
"""
import argparse
import os
import sys


import kobayashi_common as kc


def parse_args():
    p = argparse.ArgumentParser(
        description="Case 1 (Kobayashi) — base forward + adjoint runs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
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
    p.add_argument("--outdir", type=str, default="results_case1")
    p.add_argument("--run", action="store_true", default=False)
    return p.parse_args()


def run_forward(args):
    """Base forward run, uncut geometry."""
    fwd_dir = os.path.join(args.outdir, "forward")
    os.makedirs(fwd_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("BASE FORWARD RUN")
    print("=" * 60)

    model, source_cell, all_cells, mesh = kc.build_base_model(
        cut_bbox=None,
        particles=args.particles,
        batches=args.batches,
        inactive=args.inactive,
        mgxs_particles=args.mgxs_particles,
        distance_inactive=args.distance_inactive,
        distance_active=args.distance_active,
    )

    sp_path = model.run(cwd=fwd_dir)
    print(f"  Forward statepoint: {sp_path}")
    return sp_path


def run_adjoint(args, position):
    """Base adjoint run with a point source at `position`."""
    tag = kc.pos_tag(position)
    adj_dir = os.path.join(args.outdir, "adjoint", tag)
    os.makedirs(adj_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"BASE ADJOINT RUN — position {position}")
    print("=" * 60)

    model, source_cell, all_cells, mesh = kc.build_base_model(
        cut_bbox=None,
        particles=args.particles,
        batches=args.batches,
        inactive=args.inactive,
        mgxs_particles=args.mgxs_particles,
        distance_inactive=args.distance_inactive,
        distance_active=args.distance_active,
    )

    model.settings.random_ray['adjoint'] = True
    model.settings.random_ray['adjoint_source'] = kc.make_adjoint_source(position)

    sp_path = model.run(cwd=adj_dir)
    print(f"  Adjoint statepoint ({position}): {sp_path}")
    return sp_path


def main():
    args = parse_args()

    print("=" * 60)
    print("CASE 1 (KOBAYASHI) — METHOD: base forward + adjoint runs")
    print("=" * 60)
    print(f"  Output dir        : {args.outdir}")
    print(f"  Particles/batches : {args.particles} / {args.batches} "
          f"({args.inactive} inactive)")
    print(f"  Ray distances     : {args.distance_inactive} cm inactive / "
          f"{args.distance_active} cm active")
    print(f"  Energy groups     : {kc.N_GROUPS} (matched to FNSF)")
    print(f"  Adjoint positions : {kc.ADJOINT_POSITIONS}")
    print("=" * 60)

    if not args.run:
        print("\nDry run. Pass --run to execute.")
        sys.exit(0)

    os.makedirs(args.outdir, exist_ok=True)

    run_forward(args)
    for position in kc.ADJOINT_POSITIONS:
        run_adjoint(args, position)

    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)
    print(f"  Forward : {os.path.join(args.outdir, 'forward')}/")
    for position in kc.ADJOINT_POSITIONS:
        print(f"  Adjoint {position} : "
              f"{os.path.join(args.outdir, 'adjoint', kc.pos_tag(position))}/")


if __name__ == "__main__":
    main()
