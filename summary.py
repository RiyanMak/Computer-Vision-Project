import argparse
import csv
from collections import defaultdict


def table(rows, key, methods):
    groups = defaultdict(list)
    for r in rows:
        groups[(r[key] if key else "all", r["method"])].append(r)
    names = sorted({g for g, _ in groups})
    lines = [f"| {key or 'all'} | method | clips | init on target | iou | success | recovered | id switches | false pos | fps |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        for m in methods:
            g = groups.get((name, m))
            if not g:
                continue
            mean = lambda k: sum(float(r[k]) for r in g) / len(g)
            total = lambda k: sum(int(r[k]) for r in g)
            rec = f"{total('recovered')}/{total('events')}" if total("events") else "-"
            lines.append(f"| {name} | {m} | {len(g)} | {total('init_ok')}/{len(g)} | {mean('iou'):.3f} | {mean('success'):.3f} | {rec} | "
                         f"{total('id_switches')} | {total('false_pos')} | {mean('fps'):.2f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="outputs/eval/results.csv")
    parser.add_argument("--out", default="outputs/eval/summary.md")
    args = parser.parse_args()

    with open(args.results) as f:
        rows = list(csv.DictReader(f))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    # iou and success are means over clips, counts are summed
    parts = [table(rows, None, methods)]
    for key in ("source", "object", "scene"):
        parts.append(table(rows, key, methods))
    clips = ["| clip | method | init on target | iou | success | recovered | id switches | false pos |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rec = f"{r['recovered']}/{r['events']}" if int(r["events"]) else "-"
        clips.append(f"| {r['clip']} | {r['method']} | {r['init_ok']} | {float(r['iou']):.3f} | {float(r['success']):.3f} | {rec} | "
                     f"{r['id_switches']} | {r['false_pos']} |")
    parts.append("\n".join(clips))
    text = "\n\n".join(parts) + "\n"
    with open(args.out, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
