import argparse
import csv
import os

import cv2

from src.video import write_video

FIELDS = ["clip", "prompt", "source", "object", "scene"]


def add_clip(data, row):
    # add or replace a clip in clips.csv
    path = os.path.join(data, "clips.csv")
    clips = []
    if os.path.exists(path):
        with open(path) as f:
            clips = [c for c in csv.DictReader(f) if c["clip"] != row["clip"]]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(clips + [row])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, help="<clip>_gt.csv from cvat_conversion.py")
    parser.add_argument("--video", required=True, help="the video that was labeled in cvat")
    parser.add_argument("--clip", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--label", default="target", help="cvat label of the target")
    parser.add_argument("--source", default="self")
    parser.add_argument("--object", default="")
    parser.add_argument("--scene", default="")
    parser.add_argument("--data", default="data")
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--end", type=int, help="drop frames from here on")
    parser.add_argument("--absent", default="", help="frame ranges to force absent, e.g. 206-215,300-310")
    parser.add_argument("--max-side", type=int, default=1280)
    args = parser.parse_args()

    with open(args.gt) as f:
        rows = [r for r in csv.DictReader(f) if r["label"] == args.label]
    if not rows:
        raise SystemExit(f"no boxes with label {args.label}")
    # target can be split over several cvat tracks, prefer the visible one
    boxes = {}
    for r in rows:
        i = int(r["frame"])
        if i not in boxes or boxes[i]["outside"] == "1":
            boxes[i] = r

    # fix boxes left on screen after the target is gone
    for span in filter(None, args.absent.split(",")):
        a, b = (int(v) for v in span.split("-"))
        for i in range(a, b + 1):
            if i in boxes:
                boxes[i] = dict(boxes[i], outside="1")

    # copy frames in decode order so indices match cvat, downscaled
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames, scale = [], 1.0
    while args.end is None or len(frames) < args.end:
        ok, frame = cap.read()
        if not ok:
            break
        scale = min(1.0, args.max_side / max(frame.shape[:2]))
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    os.makedirs(args.data, exist_ok=True)
    write_video(os.path.join(args.data, args.clip + ".mp4"), frames, round(fps))

    last = max(boxes) + 1
    total = min(len(frames), last)
    with open(os.path.join(args.data, args.clip + ".csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "x1", "y1", "x2", "y2", "absent", "occluded"])
        for i in range(0, total, args.every):
            r = boxes.get(i)
            if r is not None and r["scored"] == "0":
                continue
            # outside means hidden or out of view
            if r is None or r["outside"] == "1":
                writer.writerow([i, "", "", "", "", 1, 0])
            else:
                box = [round(float(r[k]) * scale) for k in ("x1", "y1", "x2", "y2")]
                writer.writerow([i] + box + [0, int(r["occluded"] == "1")])

    add_clip(args.data, {"clip": args.clip, "prompt": args.prompt, "source": args.source,
                         "object": args.object, "scene": args.scene})
    print(f"{args.clip}: {len(frames)} frames, labels on {total} frames, scale {scale:.3f}")


if __name__ == "__main__":
    main()
