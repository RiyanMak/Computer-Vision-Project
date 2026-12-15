# Text-Guided Object Tracking in Real-World Videos

Track an object in a video from a text description using Grounding DINO and SAM 2.

## Setup

```
pip install -r requirements.txt
```

Also needs `ffmpeg` on the path. Runs on CPU but a GPU is much faster.

## Run

```
python run.py --video clip.mp4 --prompt "the red backpack"
```

Writes `outputs/<clip>_tracked.mp4` and `outputs/<clip>_boxes.csv` (box, SAM 2 object score, lost and reinit flags per frame).

Add `--no-redetect` for the baseline without re-detection.

## Web app

```
python app.py
```

Upload a video, type a description and get the tracked video back.

## Data

Each clip is `data/<clip>.mp4` with boxes on sampled frames in `data/<clip>.csv` (`frame,x1,y1,x2,y2,absent`, absent is 1 when the target is occluded or out of view). `data/clips.csv` lists `clip,prompt,category,tags,video`. Tags are `occlusion`, `out_of_view` and `distractor` (look-alike objects in view), separated by `;`. Set `video` when several targets share one video, so each target gets its own clip name and csv.

Label a recorded clip every 10 frames:

```
python label.py --video data/backpack.mp4 --out data/backpack.csv
```

Or label in CVAT, export as CVAT for video 1.1, run Alen's `cvat_conversion.py` on the xml and convert its `<clip>_gt.csv` (mark the target outside in CVAT when it is fully hidden or out of view):

```
python cvat.py --gt annotations/backpack_gt.csv --clip backpack --prompt "the red backpack" --category backpack --tags "occlusion;distractor"
```

Get a 200 frame LaSOT test clip with its boxes. Occlusion and out of view tags come from LaSOT's flags. Without `--prompt` it uses the long LaSOT description:

```
python lasot.py --seq mouse-1 --start 380 --prompt "mouse"
```

The 27 LaSOT test clips (start frame, short prompt) are listed in `lasot_clips.txt`. Fetch them all with `python lasot_all.py`.

## Eval

```
python eval.py
```

Runs the baseline and the full system on every clip in `data/clips.csv` and writes `outputs/eval/results.csv`.

- iou: mean box IoU over annotated frames where the target is visible
- success: share of those frames with IoU >= 0.5
- fps: processing speed
- recovered: reappearances where the target is found again within 30 frames
- id_switches: times the output moves from the target to something else
- false_pos: annotated frames with a box that does not touch the target
- fp_visible: false positives while the target is in view (usually a look-alike)
- iou_after_absent: mean IoU in the 30 frames after the target comes back

Add `--head outputs/b51/head.pt` to also run the full system with the Basketball-51 head (`head` method).

Break the results down by object category and tag:

```
python summary.py
```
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

## Colab

The GPU runs were done on Colab (T4). `colab/lasot_eval.ipynb` mounts Drive and starts `colab/run.sh` (`prep.py` downloads the 27 clips in `lasot_clips.txt`, then baseline and ours eval) and `colab/b51.sh` (Basketball-51 pseudo tracks, head training, then head eval) in the background, writing logs and results to `MyDrive/cv4391`. `colab/train_head.ipynb` is the head training run with its outputs. Both read a Kaggle token from the Colab secret `KAGGLE_API_TOKEN`.

`thresh.py` finds the head similarity threshold that keeps the same share of true matches on held-out games as 0.85 with plain CLIP.
