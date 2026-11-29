import argparse
import csv
import os
import xml.etree.ElementTree as ET


def truthy(value, default=True):
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("true", "1", "yes")


def parse(xml_path):
    root = ET.parse(xml_path).getroot()
    size = root.findtext("meta/task/size") or root.findtext("meta/job/size") or "?"
    rows = []
    for track in root.iter("track"):
        label, tid = track.get("label"), track.get("id")
        for box in track.iter("box"):
            attrs = {a.get("name"): (a.text or "") for a in box.iter("attribute")}
            rows.append({
                "frame": int(box.get("frame")),
                "label": label,
                "track_id": tid,
                "x1": float(box.get("xtl")), "y1": float(box.get("ytl")),
                "x2": float(box.get("xbr")), "y2": float(box.get("ybr")),
                "outside": int(box.get("outside")),
                "occluded": int(box.get("occluded")),
                "keyframe": int(box.get("keyframe", 0)),
                "visibility": attrs.get("visibility", "").strip(),
                "scored": int(truthy(attrs.get("scored"), default=True)),
            })
    rows.sort(key=lambda r: (r["label"], int(r["track_id"]), r["frame"]))
    return rows, size


def ranges(frames):
    """Collapse a sorted list of frame numbers into (start, end) runs."""
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def events_for_track(track_rows, fmt):
    lines = []
    prev_out, prev_occ, seen_visible = 1, 0, False
    for r in track_rows:
        f, out, occ = r["frame"], r["outside"], r["occluded"]
        if prev_out and not out:
            lines.append(f"  {'first visible' if not seen_visible else 'back in view'}: {fmt(f)}")
            seen_visible = True
        if out and not prev_out:
            lines.append(f"  leaves view / track ends: {fmt(f)}")
        if occ and not prev_occ and not out:
            lines.append(f"  occlusion starts: {fmt(f)}")
        if not occ and prev_occ and not out:
            lines.append(f"  occlusion ends (reappears): {fmt(f)}")
        prev_out, prev_occ = out, occ
    unscored = [r["frame"] for r in track_rows if not r["scored"] and not r["outside"]]
    for a, b in ranges(unscored):
        lines.append(f"  unscored (visible but excluded): {a}-{b}")
    return lines


def convert(xml_path, fps=None):
    rows, size = parse(xml_path)
    if not rows:
        print(f"{xml_path}: no boxes found. Is this 'CVAT for video 1.1'?")
        return

    stem = os.path.splitext(os.path.basename(xml_path))[0]
    folder = os.path.dirname(os.path.abspath(xml_path))
    if stem == "annotations":
        stem = os.path.basename(folder)
    gt_path = os.path.join(folder, f"{stem}_gt.csv")
    ev_path = os.path.join(folder, f"{stem}_events.txt")

    with open(gt_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fmt = (lambda fr: f"frame {fr} (~{fr / fps:.1f}s)") if fps else (lambda fr: f"frame {fr}")

    out_lines = [f"clip: {stem}", f"task size (frames): {size}", ""]
    tracks = {}
    for r in rows:
        tracks.setdefault((r["label"], r["track_id"]), []).append(r)
    for (label, tid), trs in tracks.items():
        visible = [r for r in trs if not r["outside"]]
        out_lines.append(f"[{label}] track {tid}: {len(trs)} rows, "
                         f"outside={sum(r['outside'] for r in trs)}, "
                         f"occluded={sum(r['occluded'] for r in trs)}, "
                         f"unscored={sum(1 - r['scored'] for r in trs if not r['outside'])}")
        vis_values = sorted({r["visibility"] for r in visible if r["visibility"]})
        out_lines.append(f"  visibility values seen: {vis_values or 'none (attribute missing?)'}")
        out_lines.extend(events_for_track(trs, fmt))
        out_lines.append("")

    text = "\n".join(out_lines)
    with open(ev_path, "w") as f:
        f.write(text)

    print(f"--- {xml_path}")
    print(text)
    print(f"wrote {gt_path}\nwrote {ev_path}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CVAT for video 1.1 xml -> <clip>_gt.csv and <clip>_events.txt")
    parser.add_argument("xml", nargs="+")
    parser.add_argument("--fps", type=float, help="video fps, to print event times in seconds")
    args = parser.parse_args()
    for path in args.xml:
        convert(path, args.fps)
