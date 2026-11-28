import csv
import os

FIELDS = ["clip", "prompt", "category", "tags", "video"]


def load_clips(data):
    with open(os.path.join(data, "clips.csv")) as f:
        return list(csv.DictReader(f))


def add_clip(data, clip, prompt, category="", tags="", video=""):
    path = os.path.join(data, "clips.csv")
    clips = load_clips(data) if os.path.exists(path) else []
    clips = [c for c in clips if c["clip"] != clip]
    clips.append({"clip": clip, "prompt": prompt, "category": category, "tags": tags, "video": video})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(clips)
