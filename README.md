# Text-Guided Object Tracking in Real-World Videos

Track an object in a video from a text description using Grounding DINO and SAM 2.

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
```

Also needs `ffmpeg` on the path. Runs on CPU but a GPU is much faster (plain `pip install torch` on Windows gives the CPU build). If Hugging Face downloads fail with an expired token, run `hf auth logout` or set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`.

## Run

```
python run.py --video clip.mp4 --prompt "the red backpack"
```

Writes `outputs/<clip>_tracked.mp4` and `outputs/<clip>_boxes.csv` (box, SAM 2 object score, lost and reinit flags per frame). Frames larger than `--max-side` (1280) are downscaled first and boxes are in the downscaled frame.

Add `--no-redetect` for the baseline without re-detection.

## Web app

```
python app.py
```

Upload a video, type a description and get the tracked video back.

## Data

`raw/` holds source videos and CVAT exports (`raw/self/<clip>/`, `raw/b51/`). `data/` holds what eval uses: `data/<clip>.mp4`, boxes on every 5th frame in `data/<clip>.csv` (`frame,x1,y1,x2,y2,absent,occluded`) and one row per clip in `data/clips.csv` (`clip,prompt,source,object,scene`). Videos are git ignored, labels are committed.

- absent: the target is fully hidden or out of view, not scored for IoU
- occluded: the target is heavily occluded but boxed, scored, and coming back from it counts as a reappearance

### Label in CVAT

Re-encode first so CVAT and OpenCV agree on frame numbers, then label the target as `target`, set it outside when it is fully hidden or out of view and mark occluded when it is heavily covered. Export as CVAT for video 1.1 into `raw/self/<clip>/`.

```
ffmpeg -i in.mov -vf "scale='if(gt(iw,ih),1280,-2)':'if(gt(iw,ih),-2,1280)',fps=30" -c:v libx264 -an raw/self/backpack/backpack.mp4
python cvat_conversion.py raw/self/backpack/annotations.xml
python cvat.py --gt raw/self/backpack/backpack_gt.csv --video raw/self/backpack/backpack.mp4 --clip backpack --prompt "the red backpack" --object object --scene outdoor
```

`cvat.py` merges all CVAT tracks with the target label, downscales video and boxes to 1280 and adds the clip to `data/clips.csv`. `--absent 206-215` marks frames where an interpolated box was left after the target left, `--end` drops a broken tail.

### Label without CVAT

```
python label.py --video raw/b51/b51_wizards.mp4 --clip b51_wizards --source b51 --object person --scene sports
```

The Basketball-51 test clip `raw/b51/b51_wizards.mp4` (3p1_v161_013014, first 50 frames) comes from a game held out of head training and is not among the 40 clips used for validation.

Shows every 5th frame enlarged with the previous box in yellow. Drag a box and press Enter, or press c when the target is not visible. Asks for the text description after the first box.

### LaSOT

Get a 200 frame LaSOT test clip with its description and boxes:

```
python lasot.py --seq mouse-1 --start 380
```

The LaSOT clips use these start frames: mouse-1 380, cup-1 0, bottle-18 440, mouse-8 80, dog-1 520, hat-1 1560, person-5 2100, umbrella-9 0, dog-19 420, basketball-14 1340.

## Eval

```
python eval.py --head outputs/b51/head.pt
python summary.py
```

Runs the baseline, the full system and the full system with the basketball head on every clip in `data/clips.csv`, writes `outputs/eval/results.csv` and tables by source, object and scene in `outputs/eval/summary.md`. Without `--head` the head method is skipped.

- iou: mean box IoU over annotated frames where the target is visible (0 when nothing is predicted)
- success: share of those frames with IoU >= 0.5
- fps: processing speed
- recovered / events: reappearances (after absent or heavily occluded) where the target is found again with IoU >= 0.5 within 30 frames
- id_switches: times the output goes from on the target to off it while the target is visible (on = box centre inside the target box)
- false_pos: annotated frames with a box that is off the target or while the target is absent

## Appearance training on Basketball-51

Basketball-51 has no boxes, so training uses pseudo tracks. Grounding DINO finds players on sampled frames, boxes are linked by IoU into tracks, and crops of the same track are positives while other players in the clip are negatives. CLIP stays frozen and only a small head on its image features is trained. Whole games are held out for validation.

```
pip install kagglehub
python -c "import kagglehub; print(kagglehub.dataset_download('sarbagyashakya/basketball-51-dataset'))"
python b51.py --root "<download>/Basketball_51 dataset" --out outputs/b51 --train-clips 120 --val-clips 40 --stride 6 --min-crops 3
python train.py --data outputs/b51 --out outputs/b51/head.pt
```

`train.py` prints val retrieval accuracy (the last crop of each track matched back to the first crop among all tracks in its clip) for plain CLIP and for the head.

Use the head in tracking or eval with `--head outputs/b51/head.pt`. Its similarities are on a different scale than plain CLIP, so set `--sim-thresh` to match. On held-out games 0.49 with the head keeps the same share of true matches as 0.85 with plain CLIP.
