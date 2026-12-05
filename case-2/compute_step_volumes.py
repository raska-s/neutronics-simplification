"""
Sum solid volumes in STEP files, grouped by material prefix.

Usage: python compute_step_volumes.py <file.step> [<file.step> ...]
"""
import sys
import cadquery as cq
from step_to_dagmc import parse_step_material_tags


def volumes_by_tag(step_path):
    tags = parse_step_material_tags(step_path)
    solids = cq.importers.importStep(step_path).val().Solids()

    if tags is None:
        raise RuntimeError(f"{step_path}: name parsing failed")
    if len(tags) != len(solids):
        raise RuntimeError(
            f"{step_path}: {len(tags)} tags vs {len(solids)} solids - "
            "ordering assumption does not hold, do not trust the result"
        )

    return list(zip(tags, [s.Volume() for s in solids]))


def main(paths):
    for p in paths:
        pairs = volumes_by_tag(p)
        total_all = sum(v for _, v in pairs)
        total_struct = sum(
            v for t, v in pairs
            if not (t.startswith("void") or t.startswith("air"))
        )
        print(f"\n=== {p} ===")
        for t, v in sorted(pairs):
            print(f"  {t:30s} {v:18.2f}")
        print(f"  {'TOTAL all':30s} {total_all:18.2f}  "
              f"({total_all/1e9:.3f} m^3 if native units are mm)")
        print(f"  {'TOTAL structural':30s} {total_struct:18.2f}  "
              f"({total_struct/1e9:.3f} m^3 if native units are mm)")


if __name__ == "__main__":
    main(sys.argv[1:])