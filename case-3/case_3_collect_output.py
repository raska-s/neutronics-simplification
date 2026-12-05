"""
Build case3_flux_by_group.csv (Original, then increasing p) from
case3_autobounds.csv, written by case_3_comparison.py --csv.
"""

import csv

IN_PATH = "case3_autobounds.csv"
OUT_PATH = "case3_flux_by_group.csv"

# (row label for the plot's x-axis, p value as it appears in the 'p' column)
ORDER = [("Original", "0"), ("1e-4", "1e-4"), ("1e-3", "1e-3"), ("1e-2", "1e-2"), ("1e-1", "1e-1")]


def main():
    with open(IN_PATH, newline="") as f:
        by_p = {r["p"]: r for r in csv.DictReader(f)}

    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["threshold", "p", "g1", "g2", "g3", "g4", "total"])
        for label, p in ORDER:
            r = by_p[p]
            writer.writerow([label, p, r["g1_mean"], r["g2_mean"], r["g3_mean"], r["g4_mean"], r["total_mean"]])

    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()