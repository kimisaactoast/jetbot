#!/usr/bin/env python3
"""Compare run_batch.py results side by side (per-tile pass rates, whole-course results).

    python tools/compare.py v18=out/calib_v18 v19b=out/final_v19b ...

Each folder is a run_batch.py output folder; its log (the console output saved as <folder>.log next to it,
or log.txt inside it) provides the per-tile table, the summary CSV the per-run numbers.
Per-tile pass rate = of all the tiles of that type the robot reached, the share it got past.
"""
import csv
import glob
import os
import re
import sys


def parse_log(text):
    tiles = {}
    for m in re.finditer(r"^\s{4}(\S+)\s+(\d+) ->\s+(\d+)\s+([\d.]+)%", text, re.M):
        tiles[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return tiles


def main():
    sets = [a.split("=", 1) for a in sys.argv[1:]]
    names = [n for n, _ in sets]
    rows, tiles = {}, {}
    for name, folder in sets:
        csvs = glob.glob(os.path.join(folder, "summary_*.csv"))
        rows[name] = list(csv.DictReader(open(csvs[0]))) if csvs else []
        log = folder.rstrip("/") + ".log"
        if not os.path.exists(log):
            log = os.path.join(folder, "log.txt")
        tiles[name] = parse_log(open(log).read()) if os.path.exists(log) else {}
    print("| | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    cells = []
    for n in names:
        ok = sum(r["outcome"] == "FINISHED" for r in rows[n])
        cells.append("%d/%d (%.0f%%)" % (ok, len(rows[n]), 100.0 * ok / max(len(rows[n]), 1)))
    print("| finished the whole course | " + " | ".join(cells) + " |")
    cells = []
    for n in names:
        f = [float(r["progress_mm"]) / float(r["route_mm"]) for r in rows[n]]
        cells.append("%.0f%%" % (100.0 * sum(f) / max(len(f), 1)))
    print("| average share of the route completed | " + " | ".join(cells) + " |")
    styles = sorted({s for n in names for s in tiles[n]}, key=lambda s: -sum(tiles[n].get(s, (0, 0))[0] for n in names))
    for s in styles:
        cells = []
        for n in names:
            seen, failed = tiles[n].get(s, (0, 0))
            cells.append("%.0f%% (%d)" % (100.0 * (seen - failed) / seen, seen) if seen else "-")
        print("| %s | %s |" % (s, " | ".join(cells)))


if __name__ == "__main__":
    main()
