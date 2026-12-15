import argparse
import csv
import os
import time

import torch

from src.detect import Detector
from src.embed import Embedder
from src.track import Tracker, is_lost, mask_to_box
from src.video import draw, read_frames, write_video


def pick(frame, boxes, ref, embedder, sim_thresh):
    if len(boxes) == 0:
        return None
    if ref is None:
        return boxes[0]
    # closest to original target
    sims = [float(ref @ embedder(frame, b)) for b in boxes]
    best = max(range(len(boxes)), key=lambda i: sims[i])
    return boxes[best] if sims[best] >= sim_thresh else None


def track(frames, prompt, detector, tracker, embedder, score_thresh=0.5, area_jump=2.0,
          sim_thresh=0.85, redetect_every=5, redetect=True):
    tracker.reset()
    rows, vis = [], []
    prev_area, lost, ref, misses = 0, True, None, 0
    for idx, frame in enumerate(frames):
        mask, score = tracker.step(idx, frame)
        lost = is_lost(mask, score, prev_area, score_thresh, area_jump)
        new_box = None
        # give sam2 a few frames to recover first
        due = not tracker.started or (redetect and misses > 0)
        if lost and due and misses % redetect_every == 0:
            boxes, _ = detector(frame, prompt)
            new_box = pick(frame, boxes, ref, embedder, sim_thresh)
            if new_box is not None:
                if ref is None:
                    ref = embedder(frame, new_box)
                # drop old memory
                tracker.reset()
                mask, score = tracker.step(idx, frame, new_box)
                lost = is_lost(mask, score, 0, score_thresh, area_jump)
        # compare against last good mask so a size jump stays lost
        if not lost:
            prev_area = int((mask > 0).sum())
        misses = misses + 1 if lost else 0
        if lost:
            mask = None
        box = mask_to_box(mask)
        rows.append([idx, score, int(lost), int(new_box is not None)] + (box or ["", "", "", ""]))
        vis.append(draw(frame, mask, box, lost))
    return rows, vis


def save(rows, vis, fps, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    video_path = os.path.join(out_dir, f"{name}_tracked.mp4")
    write_video(video_path, vis, fps)
    with open(os.path.join(out_dir, f"{name}_boxes.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "score", "lost", "reinit", "x1", "y1", "x2", "y2"])
        writer.writerows(rows)
    return video_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--score-thresh", type=float, default=0.5)
    parser.add_argument("--area-jump", type=float, default=2.0)
    parser.add_argument("--sim-thresh", type=float, default=0.85)
    parser.add_argument("--redetect-every", type=int, default=5)
    parser.add_argument("--no-redetect", action="store_true")
    parser.add_argument("--head", help="trained appearance head")
    parser.add_argument("--max-side", type=int, default=1280, help="downscale frames larger than this")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = Detector(device)
    tracker = Tracker(device)
    embedder = Embedder(device, head=args.head)
    frames, fps = read_frames(args.video, args.max_side)

    start = time.time()
    rows, vis = track(frames, args.prompt, detector, tracker, embedder, args.score_thresh,
                      args.area_jump, args.sim_thresh, args.redetect_every, not args.no_redetect)
    elapsed = time.time() - start

    name = os.path.splitext(os.path.basename(args.video))[0]
    save(rows, vis, fps, args.out, name)
    print(f"{len(frames)} frames {len(frames) / elapsed:.2f} fps on {device}")


if __name__ == "__main__":
    main()
