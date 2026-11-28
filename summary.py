import argparse
import csv
from collections import defaultdict

METRICS = ["iou", "success", "iou_after_absent", "fp_visible", "id_switches"]


def mean(vals):
    vals = [float(v) for v in vals if v != ""]
    return sum(vals) / len(vals) if vals else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="outputs/eval/results.csv")
    parser.add_argument("--out", default="outputs/eval/summary.csv")
    args = parser.parse_args()

    with open(args.results) as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for r in rows:
        keys = [("all", "all"), ("category", r["category"])] + [("tag", t) for t in r["tags"].split(";") if t]
        for key in keys:
            groups[key + (r["method"],)].append(r)

    out = []
    for (kind, name, method), rs in sorted(groups.items()):
        rec = [r["recovered"].split("/") for r in rs]
        found, events = sum(int(a) for a, _ in rec), sum(int(b) for _, b in rec)
        row = {"group": kind, "name": name, "method": method, "clips": len(rs)}
        row.update({m: round(mean(r[m] for r in rs), 3) for m in METRICS})
        row["recovered"] = f"{found}/{events}"
        out.append(row)
        print(row)

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()
