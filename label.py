import argparse
import csv
import os

import cv2

from cvat import add_clip
from src.video import read_frames, write_video

HELP = "drag a box around the target, ENTER/SPACE to accept, c if the target is hidden or out of view"


def ask_box(frame, idx, prev, zoom):
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    if prev is not None:
        # last box in yellow so the identity stays the same
        x1, y1, x2, y2 = [int(v * zoom) for v in prev]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 1)
    cv2.putText(img, f"frame {idx}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    x, y, w, h = cv2.selectROI("label (c = target not visible)", img, showCrosshair=False)
    if w == 0 or h == 0:
        return None
    return [round(x / zoom), round(y / zoom), round((x + w) / zoom), round((y + h) / zoom)]


def main():
    parser = argparse.ArgumentParser(description=HELP)
    parser.add_argument("--video", required=True)
    parser.add_argument("--clip", required=True, help="name in data/")
    parser.add_argument("--prompt", help="text description, asked for after the first box if missing")
    parser.add_argument("--source", default="self")
    parser.add_argument("--object", default="")
    parser.add_argument("--scene", default="")
    parser.add_argument("--data", default="data")
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--zoom", type=float, help="window scale, default fits about 960 px")
    args = parser.parse_args()

    frames, fps = read_frames(args.video, max_side=1280)
    zoom = args.zoom or max(1.0, 960 / max(frames[0].shape[:2]))
    print(HELP)
    rows, prev, prompt = [], None, args.prompt
    for idx in range(0, len(frames), args.every):
        box = ask_box(frames[idx], idx, prev, zoom)
        if box is None:
            rows.append([idx, "", "", "", "", 1, 0])
        else:
            rows.append([idx] + box + [0, 0])
            prev = box
        if prompt is None and box is not None:
            # close the frozen window so it is clear input is wanted here
            cv2.destroyAllWindows()
            print("\n>>> Type a description of the target here and press Enter, then labeling continues.")
            prompt = input("describe the target, e.g. 'basketball player in a white jersey': ").strip()
    cv2.destroyAllWindows()

    os.makedirs(args.data, exist_ok=True)
    write_video(os.path.join(args.data, args.clip + ".mp4"), frames, round(fps))
    with open(os.path.join(args.data, args.clip + ".csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "x1", "y1", "x2", "y2", "absent", "occluded"])
        writer.writerows(rows)
    add_clip(args.data, {"clip": args.clip, "prompt": prompt, "source": args.source,
                         "object": args.object, "scene": args.scene})
    print(f"saved {args.clip}: {len(rows)} labeled frames, prompt '{prompt}'")


if __name__ == "__main__":
    main()
