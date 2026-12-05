"""
cubit_timing_runner.py

Replay a single Coreform Cubit journal file through the Cubit Python interface,
timing every command individually, and write the result to a JSON file.

Runs one journal once. Each run uses a fresh process because Cubit caches
geometry kernel state between journals; run_case3_timing.py starts one process
per run.

Usage (normally invoked by the driver, but works standalone):

    python cubit_timing_runner.py ^
        --journal  journal_scripts_tagged/fnsf_cubit_mesh_steps_with_plasma_cut_0.0001.txt ^
        --label    p_1e-2 ^
        --rep      1 ^
        --out      results/p_1e-2_rep1.json ^
        --cubit-bin "C:/Program Files/Coreform Cubit 2025.12/bin"

Requires the Cubit bin directory on sys.path (handled by --cubit-bin).
"""

import argparse
import json
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Command classification
# ---------------------------------------------------------------------------
# Each rule is (regex, phase, kind). The FIRST matching rule wins, so order
# matters: put more specific patterns above more general ones.
#
#   phase : which stage of the pipeline the command belongs to. Timings are
#           aggregated by phase in the report.
#   kind  : "common" = part of the pipeline every geometry goes through
#           "repair" = case-specific manual intervention found by trial and error
#           "config" = settings/bookkeeping, expected to cost ~nothing
#
# A `#@phase <phase> <kind>` line in the journal overrides the classification
# of the commands that follow it, until a `#@auto` line.

RULES = [
    (r"^undo\b",                          "config",         "config"),
    (r"^reset\b",                         "config",         "config"),
    (r"^set\s+trimesher\b",               "config",         "config"),
    (r"^merge\s+tolerance\b",             "config",         "config"),

    (r"^import\s+step\b",                 "import_heal",    "common"),

    (r"^(body|volume)\b.*\bscale\b",      "transform",      "common"),
    (r"^volume\b.*\brename\b",            "transform",      "common"),
    (r"^volume\s+\d+\s+id\b",             "transform",      "common"),

    (r"^remove\s+sliver\b",               "repair_geom",    "repair"),
    (r"^regularize\b",                    "repair_geom",    "repair"),
    (r"^collapse\s+curve\b",              "repair_geom",    "repair"),
    (r"^move\s+volume\b",                 "repair_geom",    "repair"),
    (r"^create\s+brick\b",                "repair_geom",    "repair"),
    (r"^unite\s+volume\b",                "repair_geom",    "repair"),

    (r"^webcut\b",                        "webcut",         "common"),
    (r"^delete\s+volume\b",               "webcut",         "common"),

    (r"^imprint\b",                       "imprint",        "common"),
    (r"^merge\b",                         "merge",          "common"),

    (r"^playback\b",                      "blocks",         "common"),
    (r"^create\s+block\b",                "blocks",         "common"),
    (r"^block\s+\d+",                     "blocks",         "common"),
    (r"^create\s+material\b",             "blocks",         "common"),

    (r"^surface\b.*\bsize\b",             "mesh_setup",     "common"),
    (r"^surface\b.*\bscheme\b",           "mesh_setup",     "common"),
    (r"^mesh\s+vertex\b",                 "repair_mesh",    "repair"),
    (r"^mesh\s+",                         "mesh",           "common"),

    (r"^check\s+export\s+dagmc\b",        "export",         "common"),
    (r"^export\s+dagmc\b",                "export",         "common"),
]

COMPILED = [(re.compile(pat, re.IGNORECASE), phase, kind) for pat, phase, kind in RULES]


def classify(command):
    for rx, phase, kind in COMPILED:
        if rx.match(command):
            return phase, kind
    return "unclassified", "common"


# ---------------------------------------------------------------------------
# Journal parsing
# ---------------------------------------------------------------------------

MARKER = re.compile(r"^#@\s*(phase\s+(\S+)\s+(\S+)|auto)\s*$", re.IGNORECASE)


def parse_journal(path):
    """Return a list of dicts: {line_no, command, phase, kind, source}."""
    override = None
    out = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            marker = MARKER.match(line)
            if marker:
                if marker.group(1).lower() == "auto":
                    override = None
                else:
                    override = (marker.group(2), marker.group(3))
                continue
            if line.startswith("#"):
                continue
            phase, kind = override if override else classify(line)
            out.append(
                {
                    "line_no": line_no,
                    "command": line,
                    "phase": phase,
                    "kind": kind,
                    "source": "auto" if override is None else "marker",
                }
            )
    return out


def apply_path_map(command, mapping):
    """Rewrite absolute path prefixes inside a command (--path-map OLD=NEW)."""
    if not mapping:
        return command
    out = command
    for src, dst in mapping.items():
        for variant in {src, src.replace("/", "\\"), src.replace("\\", "/")}:
            idx = out.lower().find(variant.lower())
            while idx != -1:
                out = out[:idx] + dst + out[idx + len(variant):]
                idx = out.lower().find(variant.lower(), idx + len(dst))
    return out


def normalise_export(command, mode):
    """mode: 'as-is' | 'checked' | 'unchecked'.

    Rewrites every DAGMC export command to the same form so that export times
    are comparable between journals.
    """
    if mode == "as-is":
        return command
    low = command.lower()
    if mode == "checked":
        if low.startswith("export dagmc"):
            return "check " + command
        return command
    if mode == "unchecked":
        if low.startswith("check export dagmc"):
            return command[len("check "):]
        return command
    return command


# ---------------------------------------------------------------------------
# Geometry / mesh metrics
# ---------------------------------------------------------------------------

def _try(fns):
    """Call candidate functions in order, return first that succeeds."""
    for fn in fns:
        try:
            return fn()
        except Exception:
            continue
    return None


def collect_metrics(cubit, include_volume_sum=True):
    """Volume, surface and triangle counts and solid volume. Each metric tries
    several Cubit API names and is None if none of them work."""
    m = {}

    m["volumes"] = _try([
        lambda: len(cubit.get_entities("volume")),
        lambda: cubit.get_volume_count(),
    ])
    m["surfaces"] = _try([
        lambda: len(cubit.get_entities("surface")),
        lambda: cubit.get_surface_count(),
    ])
    m["curves"] = _try([
        lambda: len(cubit.get_entities("curve")),
        lambda: cubit.get_curve_count(),
    ])
    m["tris"] = _try([
        lambda: cubit.get_tri_count(),
        lambda: len(cubit.get_entities("tri")),
    ])
    m["nodes"] = _try([
        lambda: cubit.get_node_count(),
        lambda: len(cubit.get_entities("node")),
    ])

    if include_volume_sum:
        vols = _try([lambda: cubit.get_entities("volume")])
        if vols:
            total = 0.0
            per_volume = {}
            ok = True
            for vid in vols:
                v = _try([lambda vid=vid: cubit.get_volume_volume(vid)])
                if v is None:
                    ok = False
                    break
                total += v
                per_volume[str(vid)] = v
            if ok:
                # In model units (the journals scale by 0.1 on import)
                m["solid_volume_model_units"] = total
                m["per_volume"] = per_volume

    return m


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--journal", required=True)
    ap.add_argument("--label", required=True,
                    help="Short identifier for this geometry, e.g. base, p_1e-2")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cubit-bin", default=None,
                    help="Directory containing the cubit python module")
    ap.add_argument("--path-map", action="append", default=[],
                    help="SRC=DST path rewrite, repeatable")
    ap.add_argument("--export-mode", default="checked",
                    choices=["as-is", "checked", "unchecked"])
    ap.add_argument("--force-undo-off", action="store_true", default=True)
    ap.add_argument("--allow-undo", dest="force_undo_off", action="store_false",
                    help="Do NOT force undo off (not recommended: the base "
                         "journal enables undo and the cut journals do not, "
                         "which biases the comparison)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Parse and classify without launching Cubit")
    args = ap.parse_args()

    mapping = {}
    for item in args.path_map:
        if "=" not in item:
            sys.exit("--path-map expects SRC=DST, got: %s" % item)
        src, dst = item.split("=", 1)
        mapping[src] = dst

    commands = parse_journal(args.journal)

    if args.dry_run:
        for c in commands:
            print("%-14s %-7s %s" % (c["phase"], c["kind"], c["command"][:110]))
        return

    if args.cubit_bin:
        sys.path.append(args.cubit_bin)
    import cubit  # noqa: E402

    cubit.init([
        "cubit",
        "-nojournal",
        "-noecho",
        "-nographics",
        "-information", "off",
        "-warning", "off",
    ])

    record = {
        "label": args.label,
        "rep": args.rep,
        "journal": os.path.abspath(args.journal),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "cubit_version": _try([lambda: cubit.get_version()]),
        "export_mode": args.export_mode,
        "undo_forced_off": bool(args.force_undo_off),
        "commands": [],
        "metrics": {},
    }

    cubit.cmd("reset")
    if args.force_undo_off:
        cubit.cmd("undo off")

    errors_before = _try([lambda: cubit.get_error_count()]) or 0
    wall_start = time.perf_counter()

    for c in commands:
        cmd = c["command"]

        # `reset` mid-journal would discard the model; the leading reset is
        # already done above. Skip any reset that appears in the file.
        if cmd.lower().startswith("reset"):
            continue
        # Respect the forced undo setting over whatever the journal says.
        if args.force_undo_off and cmd.lower().startswith("undo "):
            continue

        cmd = apply_path_map(cmd, mapping)
        cmd = normalise_export(cmd, args.export_mode)

        t0 = time.perf_counter()
        failed = False
        try:
            cubit.cmd(cmd)
        except Exception as exc:  # keep going; a failed command is data
            failed = True
            err_text = str(exc)
        t1 = time.perf_counter()

        errors_after = _try([lambda: cubit.get_error_count()]) or errors_before
        new_errors = errors_after - errors_before
        errors_before = errors_after

        entry = {
            "line_no": c["line_no"],
            "command": cmd,
            "phase": c["phase"],
            "kind": c["kind"],
            "classified_by": c["source"],
            "seconds": t1 - t0,
            "cubit_errors": new_errors,
            "raised": failed,
        }
        if failed:
            entry["exception"] = err_text
        record["commands"].append(entry)

        print("[%7.2fs] %-14s %s" % (t1 - t0, c["phase"], cmd[:90]), flush=True)

    record["wall_seconds"] = time.perf_counter() - wall_start
    record["metrics"] = collect_metrics(cubit)
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)

    total_errors = sum(c["cubit_errors"] for c in record["commands"])
    print("\nwall: %.1f s   cubit errors: %d   -> %s"
          % (record["wall_seconds"], total_errors, args.out))


if __name__ == "__main__":
    main()
