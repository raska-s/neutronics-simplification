"""
run_case3_timing.py

Driver for the Case 3 (ST-FNSF) geometry preparation timing study.

Runs each geometry N times, one fresh Cubit process per run, and writes one JSON
per run into --results. Runs are interleaved repeat-major (every geometry once,
then every geometry again) so that thermal throttling or background load on the
machine does not land disproportionately on one geometry.

Usage (Windows, from a directory containing step/, dagmc/ and the
assign_blocks*.jou files):

    python run_case3_timing.py ^
        --journals journal_scripts_tagged ^
        --results  results ^
        --reps 3 --export-mode unchecked ^
        --cubit-bin "C:/Program Files/Coreform Cubit 2025.12/bin"

Keep the geometry on a local drive so the import time reflects the geometry
rather than the disk. --dry-run prints how each command is classified.
"""

import argparse
import json
import os
import subprocess
import sys
import time


# ---------------------------------------------------------------------------
# Geometry manifest
# ---------------------------------------------------------------------------
# label            : identifier used in filenames and the final table
# journal          : filename inside --journals
# p                : threshold as reported in the paper (None for the base model)
# in_paper         : whether this geometry appears in the results tables
#
# Journal file names use the threshold as a fraction; p is a percentage:
#     min0.001 -> p = 1e-1,  min0.0001 -> 1e-2,  min0.00001 -> 1e-3,
#     min0.000001 -> 1e-4,  min0.01 -> 1 (not reported)

GEOMETRIES = [
    {"label": "base",   "stem": "fnsf_cubit_mesh_steps_with_plasma",
     "p": None,   "in_paper": True},
    {"label": "p_1e-1", "stem": "fnsf_cubit_mesh_steps_with_plasma_cut_0.001",
     "p": "1e-1", "in_paper": True},
    {"label": "p_1e-2", "stem": "fnsf_cubit_mesh_steps_with_plasma_cut_0.0001",
     "p": "1e-2", "in_paper": True},
    {"label": "p_1e-3", "stem": "fnsf_cubit_mesh_steps_with_plasma_cut_0.00001",
     "p": "1e-3", "in_paper": True},
    {"label": "p_1e-4", "stem": "fnsf_cubit_mesh_steps_with_plasma_cut_0.000001",
     "p": "1e-4", "in_paper": True},
    # Not reported in the paper
    {"label": "p_1e0",  "stem": "fnsf_cubit_mesh_steps_with_plasma_cut_0.01",
     "p": "1e0",  "in_paper": False},
]


EXTENSIONS = [".jou", ".txt", ".cub", ""]


def resolve(directory, stem):
    """Find a journal by stem regardless of extension. Stems contain dots
    (cut_0.0001), so splitext is not safe; match explicitly instead."""
    for ext in EXTENSIONS:
        candidate = os.path.join(directory, stem + ext)
        if os.path.isfile(candidate):
            return candidate
    target = stem.lower()
    if os.path.isdir(directory):
        for name in sorted(os.listdir(directory)):
            low = name.lower()
            if low == target or any(ext and low == target + ext
                                    for ext in EXTENSIONS):
                return os.path.join(directory, name)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--journals", required=True,
                    help="Directory containing the .jou files")
    ap.add_argument("--results", required=True,
                    help="Directory to write per-run JSON into")
    ap.add_argument("--reps", type=int, default=4,
                    help="Total repeats per geometry, including one warm-up")
    ap.add_argument("--cubit-bin", required=True)
    ap.add_argument("--path-map", action="append", default=[])
    ap.add_argument("--export-mode", default="checked",
                    choices=["as-is", "checked", "unchecked"])
    ap.add_argument("--only", action="append", default=[],
                    help="Restrict to these labels, repeatable")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Do not re-run a (label, rep) whose JSON already exists")
    ap.add_argument("--strict", action="store_true",
                    help="Abort if any journal in GEOMETRIES is missing, "
                         "instead of skipping it")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the classification for each journal and stop")
    args = ap.parse_args()

    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "cubit_timing_runner.py")
    if not os.path.exists(runner):
        sys.exit("cannot find cubit_timing_runner.py next to this script")

    geoms = [g for g in GEOMETRIES
             if not args.only or g["label"] in args.only]

    resolved, absent = [], []
    for g in geoms:
        path = resolve(args.journals, g["stem"])
        if path is None:
            absent.append(g)
        else:
            g = dict(g)
            g["journal_path"] = path
            resolved.append(g)

    if absent:
        print("Not found in %s, skipping:" % args.journals)
        for g in absent:
            print("    %-8s %s" % (g["label"], g["stem"]))
        if args.strict:
            sys.exit("aborting because --strict was given")
        print()

    if not resolved:
        sys.exit("no journals found in %s" % args.journals)
    geoms = resolved

    os.makedirs(args.results, exist_ok=True)
    with open(os.path.join(args.results, "manifest.json"), "w") as fh:
        json.dump({"geometries": geoms, "reps": args.reps,
                   "export_mode": args.export_mode}, fh, indent=2)

    base_cmd = [sys.executable, runner,
                "--cubit-bin", args.cubit_bin,
                "--export-mode", args.export_mode]
    for pm in args.path_map:
        base_cmd += ["--path-map", pm]

    if args.dry_run:
        for g in geoms:
            print("\n=== %s (%s) ===" % (g["label"],
                                           os.path.basename(g["journal_path"])))
            subprocess.run(base_cmd + [
                "--journal", g["journal_path"],
                "--label", g["label"], "--out", os.devnull, "--dry-run"])
        return

    total = len(geoms) * args.reps
    done = 0
    t_start = time.time()

    for rep in range(1, args.reps + 1):
        for g in geoms:
            done += 1
            out = os.path.join(args.results, "%s_rep%d.json" % (g["label"], rep))
            tag = "warm-up" if rep == 1 else "rep %d" % rep

            if args.skip_existing and os.path.exists(out):
                print("[%d/%d] %s %s -- exists, skipping"
                      % (done, total, g["label"], tag))
                continue

            print("\n" + "=" * 72)
            print("[%d/%d] %s  %s   (elapsed %.0f min)"
                  % (done, total, g["label"], tag, (time.time() - t_start) / 60))
            print("=" * 72, flush=True)

            cmd = base_cmd + [
                "--journal", g["journal_path"],
                "--label", g["label"],
                "--rep", str(rep),
                "--out", out,
            ]
            proc = subprocess.run(cmd)
            if proc.returncode != 0:
                print("!! %s rep %d exited with code %d"
                      % (g["label"], rep, proc.returncode))

    print("\nAll runs finished in %.0f min. Results in %s"
          % ((time.time() - t_start) / 60, args.results))


if __name__ == "__main__":
    main()