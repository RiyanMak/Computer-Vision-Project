import argparse
import csv
import os
import time

import torch

from run import save, track
from src.detect import Detector
from src.embed import Embedder
from src.track import Tracker
from src.video import read_frames


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_gt(path):
    # (frame, box or None when absent, heavily occluded)
    with open(path) as f:
        return [(int(r["frame"]),
                 None if r["absent"] == "1" else [float(r[k]) for k in ("x1", "y1", "x2", "y2")],
                 r.get("occluded") == "1")
                for r in csv.DictReader(f)]


def on_box(p, box):
    # prediction centre inside the target box
    cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def score(gt, rows, window=30):
    pred = {r[0]: ([float(v) for v in r[4:]] if r[4] != "" else None) for r in rows}
    ious, fp, switches, recovered, events = [], 0, 0, 0, 0
    on_target, prev_gone, init_ok = None, False, None
    for frame, box, occluded in gt:
        p = pred[frame]
        if box is not None:
            ious.append(iou(p, box) if p is not None else 0.0)
        # box on something that is not the target
        wrong = p is not None and (box is None or not on_box(p, box))
        fp += wrong
        # switch: was on target, now on something else while target is visible
        if p is not None and box is not None:
            # first box placed on a visible target frame
            if init_ok is None:
                init_ok = int(not wrong)
            if on_target and wrong:
                switches += 1
            on_target = not wrong
        # reacquired within window of reappearing from absence or heavy occlusion
        gone = box is None or occluded
        if not gone and prev_gone:
            events += 1
            later = [(f, b) for f, b, o in gt if frame <= f <= frame + window and b is not None]
            recovered += any(pred[f] is not None and iou(pred[f], b) >= 0.5 for f, b in later)
        prev_gone = gone
    return {
        "iou": sum(ious) / len(ious),
        "success": sum(o >= 0.5 for o in ious) / len(ious),
        "recovered": recovered,
        "events": events,
        "id_switches": switches,
        "false_pos": fp,
        "init_ok": init_ok or 0,
        "frames_scored": len(ious),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="outputs/eval")
    parser.add_argument("--head", help="trained appearance head, adds the ours_head method")
    parser.add_argument("--sim-thresh", type=float, default=0.85)
    parser.add_argument("--head-sim-thresh", type=float, default=0.49)
    parser.add_argument("--methods", default="baseline,ours,ours_head")
    parser.add_argument("--clips", help="comma separated subset of clips")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = Detector(device)
    tracker = Tracker(device)
    embedder = Embedder(device)
    methods = {"baseline": (embedder, args.sim_thresh, False), "ours": (embedder, args.sim_thresh, True)}
    if args.head:
        methods["ours_head"] = (Embedder(device, head=args.head), args.head_sim_thresh, True)
    methods = {m: methods[m] for m in args.methods.split(",") if m in methods}

    with open(os.path.join(args.data, "clips.csv")) as f:
        clips = list(csv.DictReader(f))
    if args.clips:
        clips = [c for c in clips if c["clip"] in args.clips.split(",")]
    results = []
    for clip in clips:
        frames, fps = read_frames(os.path.join(args.data, clip["clip"] + ".mp4"))
        gt = load_gt(os.path.join(args.data, clip["clip"] + ".csv"))
        for method, (emb, sim, redetect) in methods.items():
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.time()
            rows, vis = track(frames, clip["prompt"], detector, tracker, emb, sim_thresh=sim, redetect=redetect)
            if device == "cuda":
                torch.cuda.synchronize()
            res = {k: v for k, v in clip.items() if k != "prompt"}
            res.update({"method": method, "fps": len(frames) / (time.time() - start)})
            res.update(score(gt, rows))
            save(rows, vis, fps, os.path.join(args.out, method), clip["clip"])
            results.append(res)
            print(res, flush=True)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "results.csv")
    if args.clips and os.path.exists(path):
        # keep earlier results for the other clips
        done = {(r["clip"], r["method"]) for r in results}
        with open(path) as f:
            old = [r for r in csv.DictReader(f) if (r["clip"], r["method"]) not in done]
        results = old + results
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
