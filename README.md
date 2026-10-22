# Umbrella Security Solutions — CCTV Video Analysis

A local-only pipeline that scans a folder of CCTV videos and decides
which ones to keep and which to delete, based on **what the videos
contain**. Four detection modes are available:

1. **Person detection** — keep clips with any human
2. **Female detection** — keep clips containing a female
3. **Male detection** — keep clips containing a male
4. **Target match** — flag clips containing a specific person, by
   **face** (high confidence) or **hair color** (medium confidence).
   Flag-only; never deletes.

Everything runs on your machine. No cloud, no API keys, no external
services. The only external network calls are one-time model downloads
(YOLO weights on first run, InsightFace weights on first mode-4 run).

---

## How it works

Modes 1-3 use a **two-stage** pipeline:

1. **YOLOv8n** (fast pre-filter) runs on every sampled frame. If it sees
   no person, the frame is discarded immediately.
2. **Qwen2.5-VL-7B** (slow VLM confirmation) runs only on frames YOLO
   flagged. It answers a single question, per mode:
   - Person mode: *is a person visible?* → `Yes` / `No`
   - Female mode: *is a woman or girl visible?* → `Female` / `Male` / `None`
   - Male mode: *is a man or boy visible?* → `Male` / `Female` / `None`

This gives you the speed of a fast detector and the accuracy of a
vision-language model, without paying the VLM cost on empty frames.
Because roughly half of motion-triggered CCTV clips contain no person
(light changes, shadows, pets), the pre-filter eliminates the majority
of expensive VLM calls.

Mode 4 (Target match) uses a **different pipeline** that does **not**
touch Qwen or LM Studio:

1. **YOLOv8n** detects person bounding boxes on every sampled frame
   (at 1920px — face recognition needs the pixels).
2. Each person crop is passed to **InsightFace** (SCRFD face detector
   + ArcFace embedding model) for face matching, and to an **HSV hue
   analyser** for hair color matching.
3. **Face match is high confidence** — a single face crossing the
   size-scaled cosine threshold flags the video and stops scanning.
4. **Hair match is medium confidence** — a frame counts as "hair
   matched" if at least one person crop's head region is ≥95% inside
   the target's hue band. If at least 2 distinct frames match, the
   whole video is flagged. Never short-circuits — the loop keeps
   looking for a face match even after a hair match appears.
5. **Every person crop is logged** to `hair_stats.csv` with its face
   score, hair hue, and hair fraction, so you can sort the CSV
   manually for deeper review.

### Gender modes: any-target-wins

Female and male modes both use a **fail-safe, positive-first** rule:

- **Female mode**: if ANY frame contains a female, keep the video —
  even if men are also present.
- **Male mode**: if ANY frame contains a male, keep the video — even
  if women are also present.

The pipeline scans every frame YOLO flags as containing a person. It
short-circuits and keeps the video the moment Qwen confirms the target
gender. It never short-circuits on the *opposite* gender — a male in
frame 2 doesn't tell you whether a female appears in frame 7. And any
ambiguous result keeps the file, never deletes it.

A **mixed-gender video** (both men and women) is kept by **both**
female mode and male mode. That's intentional: each mode answers "does
this video contain the thing I'm looking for?", not "what is the
dominant gender?"

### Mode 4: two confidence tiers

Every video processed in mode 4 lands in one of four buckets:

| Bucket | Meaning | How to act |
| :--- | :--- | :--- |
| **matched** | Face match (high confidence) | Review first — almost certainly the target |
| **matched_hair** | Hair match only (medium confidence) | Review next — verify by eye, expect ~10% false positives |
| **no_match** | Person present, nothing matched | Review last, if you want completeness |
| **empty** | No person detected at all | YOLO missed the person entirely — rare |

Face matches short-circuit and save a `*__FACE__*.jpg` crop to the
run's matches folder. Hair matches only flag at end-of-video and save
a `*__HAIR__*.jpg` crop. Both tiers are flag-only — **mode 4 never
deletes anything**, even if you enable delete mode.

---

## Requirements

- **Windows 10/11** (the pipeline also works on macOS/Linux with minor
  path adjustments)
- **Python 3.10-3.12** (Python 3.13 may fail to install `insightface`
  from a wheel; see Troubleshooting)
- **ffmpeg** and **ffprobe** on `PATH`
  - Windows build: https://www.gyan.dev/ffmpeg/builds/
- **LM Studio** with a vision model loaded — **required only for modes 1-3**
  - Download: https://lmstudio.ai/
  - Recommended model: `qwen2.5-vl-7b-instruct` (Q4_K_M quantization)
- **InsightFace** + **onnxruntime** — required only for mode 4
  - Installed via `pip install insightface onnxruntime`
  - First mode-4 run auto-downloads `buffalo_l` (~280 MB) to
    `~/.insightface/models/`

Mode 4 runs entirely on CPU for face and hair work, so the GPU is
free for YOLO. LM Studio can stay closed during mode 4.

---

## Setup

### 1. Clone or copy the project

Place the project folder anywhere on disk. The pipeline does not care
about the parent directory structure.

### 2. Create a virtual environment

```powershell
cd <PATH-TO-ROOT>
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If `Activate.ps1` fails with an execution policy error, run this once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

> **Note:** if you've moved the project folder since creating the
> venv, the `pip` wrapper in `venv\Scripts\` may break. Use
> `python -m pip` instead of `pip` — it always works.

Verify PyTorch sees your GPU:

```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

Should print `CUDA: True`. If it prints `False`, reinstall PyTorch with
CUDA support — otherwise YOLO will be ~40x slower.

### 4. Place the YOLO model

Download `yolov8n.pt` (~6.2 MB) and place it in one of:

```
<project root>\yolov8n.pt
<project root>\models\yolov8n.pt
<project root>\..\models\yolov8n.pt
```

The pipeline resolves the path at startup and prints which file it
loaded. If none is found, it exits with a clear error rather than
silently re-downloading.

### 5. (Optional) Prepare target reference photos

Only needed for mode 4. Place reference photos in a subfolder under
`targets\`:

```
targets\
└── <person_name>\
    ├── photo1.jpg
    ├── photo2.jpg
    └── photo3.jpg
```

**3 to 7 photos per person** is the sweet spot:
- **Diversity matters more than count.** Vary angle, lighting, and
  expression. Ten near-identical photos from one burst are worse than
  three varied photos.
- **Face must be clearly visible.** Reject photos where the face is
  blurry, obscured, or under ~30 pixels across.
- **The pipeline averages the embeddings** — one bad photo dilutes
  the target vector. Remove outliers if the startup diagnostic flags
  a low similarity-to-average score.
- **Hair color is extracted from the top 15% of each photo.** A
  reference photo where the top of the frame shows blue sky or a
  bright background will produce a wrong hue. Crop the photo so hair
  fills most of the top strip.

### 6. Start LM Studio (only if using modes 1-3)

1. Open LM Studio
2. Load the Qwen2.5-VL-7B model
3. Go to the **Local Server** tab
4. Click **Start Server** (default port 1234)

Verify the server responds:

```powershell
curl.exe http://localhost:1234/v1/models
```

You should see JSON listing your loaded model.

Modes 1-3 will fail with a clear error if LM Studio isn't running.
Mode 4 doesn't check LM Studio at all and works regardless.

---

## Usage

### Quick launcher

```powershell
.\start.ps1
```

The launcher takes no arguments. The folder path is always prompted
after mode selection.

### Direct invocation

```powershell
.\venv\Scripts\Activate.ps1
python -m src.cli
```

### The interactive menu

After startup, you'll see:

```
======================================================================
MAIN MENU
======================================================================
  Delete mode : OFF (dry run)
  Qwen model  : qwen2.5-vl-7b-instruct
  YOLO model  : yolov8n.pt (not loaded)

  Modes:
  [1] Person detection
        Keep clips containing any human. Delete empty clips.
        512px, every 7s, 4-12 frames
  [2] Female detection
        Keep clips containing a female. Delete male-only and empty.
        768px, every 4s, 8-16 frames
  [3] Male detection
        Keep clips containing a male. Delete female-only and empty.
        768px, every 4s, 8-16 frames
  [4] Target match (face + hair)
        Flag clips containing a specific person — by face (high conf)
        or hair (medium conf). Flag only.
        1920px, every 4s, 8-20 frames

  [d] Toggle delete mode (modes 1-3 only)
  [q] Quit

  Select:
```

Pick a mode, and the pipeline prompts for whatever that mode needs:

- **Modes 1-3**: LM Studio check (only on first use), YOLO load
  (only on first use), folder path, confirmation.
- **Mode 4**: YOLO load, target reference photo path (folder or
  single file), InsightFace model load (only on first use), folder
  path, confirmation.

After the batch runs, you're back at the menu. Run as many batches as
you like without restarting the script.

### Lazy loading

Nothing heavy loads at startup. The menu appears in well under a
second on every launch:

- **LM Studio** is checked only when a mode that needs Qwen is
  selected, and re-checked on the next attempt after a failure — so
  you can start the server and try again without restarting.
- **YOLO** loads when the first mode is selected, not at launch.
  Cached for the rest of the session.
- **InsightFace** (two models — see below) loads only in mode 4, on
  first use.

This means:
- If you quit without running anything, no GPU memory is wasted.
- A failed LM Studio check leaves YOLO unloaded.
- Mode 4 doesn't touch LM Studio at all.

### Delete mode toggle `[d]`

**Delete mode is session-only.** It starts from the `DELETE_FILES`
setting in `config/settings.py` on every fresh launch, and any toggle
via `[d]` disappears the moment you exit. You cannot accidentally
carry a "delete enabled" state into a new session.

**Delete mode only affects modes 1-3.** Mode 4 is flag-only and never
deletes, regardless of the toggle.

### What you'll see during a batch

1. A run header showing mode, folder, video count, and delete status
2. Per-video results: each frame's YOLO verdict, then either Qwen's
   answer (modes 1-3) or the face/hair matching detail (mode 4)
3. A grouped summary: kept, deleted (or would-delete), failed
4. Performance analytics: YOLO vs Qwen timing and token usage
   (modes 1-3 only); face + hair counters (mode 4 only)

---

## Safety

**By default, no files are deleted.** Every fresh launch begins in
dry-run mode, no matter what happened in the previous session.

The delete toggle in the menu `[d]` enables real deletion for the
*current session only*. It reverts to the safe default as soon as you
quit.

**Mode 4 never deletes.** Every branch of the mode-4 classifier
returns `is_delete=False`. Even with the delete toggle ON, mode 4
only flags videos — it never removes them. This is enforced at the
code level (see `_classify_target` in `src/cli.py`).

**Before enabling deletion** (modes 1-3 only), run the pipeline on a
full batch in dry-run mode and manually spot-check the "WOULD DELETE"
list against the actual videos. Then enable deletion on a small,
recoverable batch first.

Any failure during analysis (LM Studio down, ffmpeg error, image decode
error) causes the video to be **kept**, never deleted. Ambiguous
gender results are also treated as "keep". It's always safer to keep a
file than to lose footage the pipeline couldn't analyze.

---

## Configuration

All tunables live in `config/settings.py`.

### Model settings (modes 1-3)

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `LM_STUDIO_MODEL` | `qwen2.5-vl-7b-instruct` | Vision model ID |
| `LM_STUDIO_URL` | `http://localhost:1234/v1/chat/completions` | Server endpoint |
| `YOLO_MODEL_NAME` | `yolov8n.pt` | YOLO weights filename |
| `YOLO_CONF_THRESHOLD` | `0.5` | Minimum YOLO confidence to flag |

### Prompts and token limits (per mode)

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `VLM_PROMPT_PERSON` | Yes/No question | Person-mode prompt |
| `VLM_MAX_TOKENS_PERSON` | `1` | Person-mode output cap |
| `VLM_PROMPT_GENDER` | Female-focused question | Female-mode prompt |
| `VLM_MAX_TOKENS_GENDER` | `3` | Female-mode output cap |
| `VLM_PROMPT_MALE` | Male-focused question | Male-mode prompt |
| `VLM_MAX_TOKENS_MALE` | `3` | Male-mode output cap |

The gender modes use 3 output tokens instead of 1 because `Female`,
`Male`, and `None` may be split across token boundaries in Qwen's
tokenizer. Three tokens gives headroom at negligible cost against
~190 vision tokens per call.

### Frame sampling (per-mode)

The frame config is now a dict per mode. Different modes have
different resolution and density needs:

| Mode | Config | Width | Interval | Frames |
| :--- | :--- | :--- | :--- | :--- |
| 1 — Person | `FRAME_CONFIG_PERSON` | 512px | 7s | 4-12 |
| 2, 3 — Gender | `FRAME_CONFIG_GENDER` | 768px | 4s | 8-16 |
| 4 — Target | `FRAME_CONFIG_FACE` | 1920px | 4s | 8-20 |

**Why the differences:**

- **Person mode** just needs to see "any human" — 512px is plenty,
  and 7s intervals cover a typical clip with 4-12 frames.
- **Gender modes** need faces clear enough for the VLM to classify
  gender. At 512px, CCTV faces are ~10px — too small. 768px gives
  ~15px — workable but marginal.
- **Mode 4** needs actual pixels for face recognition. 1920px matches
  the native width of 1080p footage. Qwen is not used in this mode,
  so higher resolution costs CPU time but no VLM tokens.

Each config has four keys: `interval_seconds`, `min_frames`,
`max_frames`, `width`. Adjust in `config/settings.py`.

### Face recognition (mode 4)

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `FACE_MATCH_THRESHOLD` | `0.5` | Base cosine threshold for large faces |
| `SCALE_THRESHOLD_FULL_PX` | `60` | Faces ≥ this use the base threshold |
| `SCALE_THRESHOLD_RELIEF` | `0.15` | Max threshold reduction for smallest faces |
| `FACE_DETECTION_THRESHOLD` | `0.5` | SCRFD detection confidence |
| `FACE_DET_SIZE` | `(1024, 1024)` | SCRFD size for footage crops |
| `REFERENCE_DET_SIZE` | `(640, 640)` | SCRFD size for reference photos |
| `MIN_FACE_SIZE_PX` | `25` | Smallest usable face (below: score unreliable) |

**Size-scaled threshold:** small faces (25-40px) produce noisier
ArcFace embeddings, so the pipeline lowers the threshold linearly for
them. With the defaults above:

| Face size | Effective threshold |
| :--- | :--- |
| 60px+ | 0.500 |
| 50px | 0.457 |
| 40px | 0.414 |
| 30px | 0.371 |
| 25px | 0.350 |

**Two-model InsightFace split:** reference photos use `det_size=640`
because empirical testing shows SCRFD at 1024 occasionally misses
clear, well-lit faces that 640 reliably catches. Footage crops use
`det_size=1024` to catch small faces. Both models share the same
ArcFace weights, so embeddings are comparable.

**Set `SCALE_THRESHOLD_RELIEF = 0.0`** to disable size-scaling and use
the base threshold uniformly.

### Hair color matching (mode 4)

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `HAIR_LOG_ENABLED` | `True` | Master switch for hair logging + flagging |
| `HAIR_HEAD_REGION_PCT` | `0.30` | Top N% of YOLO box treated as head |
| `HAIR_REFERENCE_REGION_PCT` | `0.15` | Top N% of reference photo treated as hair |
| `HAIR_HUE_TOLERANCE` | `25` | Hue distance (0-179 scale) considered a match |
| `HAIR_MIN_SATURATION` | `60` | Filter out grey/washed-out pixels |
| `HAIR_MIN_VALUE` | `40` | Filter out near-black shadow pixels |
| `HAIR_LOG_TOP_N` | `10` | Top N candidates printed at end of run |
| `HAIR_MATCH_THRESHOLD` | `0.95` | Fraction of head pixels needed for a hair hit |
| `HAIR_MATCH_MIN_FRAMES` | `2` | Distinct frames required to flag a video |

**Hair tolerance is generous** (25 = ~50° of the color wheel) because
hue shifts under different lighting and time-of-day. Warm-toned walls
and clothing will sometimes land inside the band — expected false
positive rate is ~10%. The `HAIR_MATCH_MIN_FRAMES` temporal vote
filters single-frame noise.

**Hair is a sorting signal, not a deciding signal.** A hair flag
means "someone in this video had target-like head-region colors" —
not "this video contains the target." Verify by eye.

### Logging

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `LOG_TO_FILE` | `True` | Write every `cprint()` to a per-run log file |
| `LOG_JSON_SUMMARY` | `True` | Write a machine-readable JSON summary per run |

See the **Logs and analytics** section below for what gets written.

### Safety

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `DELETE_FILES` | `False` | Initial value of the session-only delete toggle |

---

## Logs and analytics

Every run writes to `logs\`:

```
logs\
├── last_folder\
│ └── .last_folder Remembered folder path
├── matches\
│ └── run_20261022_110940\ Mode 4 only — match crops
│ ├── <stem>__fN__pM__FACE__sim0.XXX__NNpx.jpg
│ ├── <stem>__fN__pM__HAIR__frac0.XXX__hueNN.jpg
│ └── hair_stats.csv
└── run_logs\ .log + .json, one pair per run
├── run_20261022_110904.log
└── run_20261022_110904.json
```

### The `.log` file

A verbatim copy of everything that appeared in the terminal, minus ANSI
color codes. Starts with `# Run started at ...` and ends with
`# Run ended at ...`. Useful for:

- Auditing exactly what was deleted, when, and on what basis
- Debugging a batch that misbehaved (terminal scrollback is gone, but
  the log persists)
- Reviewing a run you did overnight

### The `.json` file

A structured summary of the run. Contains:

- `started_at`, `ended_at` — ISO timestamps
- `mode` — the mode name
- `folder`, `total_videos`, `delete_mode`, `frame_config`
- `buckets` — grouped results (`matched`, `matched_hair`, `no_match`,
  `empty`, `kept`, `deleted_*`, `failed`)
- `wall_clock_seconds` — total time
- `yolo` — frames analyzed, seconds
- `qwen` — frames analyzed, seconds, and token usage (modes 1-3 only)
- `face_and_hair` — counters for mode 4:
  `faces_detected`, `face_matches_found`, `hair_matches_found`,
  `matches_dir`

Load it in a script to compare runs across weeks:

```python
import json
from pathlib import Path

runs = [json.loads(p.read_text()) for p in Path("logs").glob("run_*.json")]
for r in runs:
    print(r["started_at"], r["mode"], len(r["buckets"].get("matched", [])))
```

### Match crops (mode 4 only)

Every match — face or hair — saves the triggering person crop to
`logs\matches\run_YYYYMMDD_HHMMSS\`. Filenames encode what you need
to know:

```
1__f6__p1__FACE__sim0.669__61px.jpg     ← face match, frame 6, person 1
16__f1__p1__HAIR__frac1.000__hue10.jpg  ← hair match, frame 1, person 1
```

- `FACE__` = the crop that triggered a face match (short-circuited
  the scan).
- `HAIR__` = the highest hair-fraction crop from a hair-matched video
  (the strongest evidence for that flag).

Open the `HAIR__` crops first — those are the ones that need manual
verification.

### `hair_stats.csv` (mode 4 only)

Every person crop analyzed in mode 4 gets one CSV row, sorted by
`hair_frac` descending:

```csv
video,frame,person,face_px,face_score,hair_hue,hair_frac,matched
16.mp4,1,1,30,0.3698,10.0,1.0,False
16.mp4,3,1,28,0.1146,9.0,1.0,False
9.mp4,4,1,0,,14.0,0.9981,False
...
```

The **top of the CSV** (high `hair_frac` where `matched=False`) is the
list of "hair matches that weren't face matches" — the review pile
for the hair tier. The `face_score` column being empty or very low
means the face detector either missed the face or scored it well below
threshold.

### The `last_folder` memory

The interactive menu remembers the last-used folder path in
`logs\last_folder\.last_folder`. Delete that file to reset. The
folder prompt shows the remembered path as a default.

---

## Project structure

```
Umbrella Security Solutions\
├── .gitignore
├── README.md
├── requirements.txt
├── start.ps1                       Launcher script
├── config\
│   ├── __init__.py
│   └── settings.py                 All tunables
├── models\
│   └── yolov8n.pt                  YOLO weights (git-ignored)
├── targets\                        Reference photos (mode 4)
│   └── <person_name>\
│       └── *.jpg
├── logs\                           Per-run files (git-ignored)
│   ├── last_folder\
│   ├── matches\
│   └── run_*.*
├── archive\                        Old scripts, kept locally
└── src\
    ├── __init__.py
    ├── analytics.py                Stats class
    ├── banner.py                   Colors + ASCII banner + cprint
    ├── cli.py                      Menu-driven entry point
    ├── face.py                     InsightFace wrapper (load, embed, match)
    ├── hair.py                     HSV hue extraction + matching
    ├── logging_setup.py            Per-run log + JSON writer
    ├── pipeline.py                 Four mode implementations
    ├── video.py                    ffprobe + frame streaming
    ├── vlm.py                      Qwen calls + LM Studio preflight
    └── detectors\
        ├── __init__.py
        └── person.py               YOLO person detection
```

Optional diagnostic scripts (throwaway, safe to delete):
`phase0_validate.py` (face viability test), `phase1_test.py` (embedding
quality test). These are used to decide whether a given footage batch
is viable for mode 4 before committing to a full run.

---

## Adding a new mode

The mode registry in `src/cli.py` makes adding modes straightforward.
To add, say, a mode that looks for "person carrying a bag":

### 1. Write the pipeline function

In `src/pipeline.py`, add a function with a consistent signature:

```python
def check_video_bag(video_path, yolo_model):
    """
    Returns one of: "bag_found", "no_bag", "empty", None.
    """
    ...
```

### 2. Write the classify + print helpers

In `src/cli.py`:

```python
def _classify_bag(result):
    """Bag mode: bag_found=keep, no_bag/empty=delete, None=failed."""
    if result == "bag_found":
        return ("kept", False)
    if result == "no_bag":
        return ("deleted_no_bag", True)
    if result == "empty":
        return ("deleted_empty", True)
    return ("failed", False)


def _print_bag_result(result, bucket, is_delete):
    if result == "bag_found":
        cprint("  RESULT: BAG FOUND -> KEEP", C.BRIGHT_GREEN, bold=True)
    elif result == "no_bag":
        cprint("  RESULT: NO BAG -> DELETE CANDIDATE",
               C.BRIGHT_RED, bold=True)
    elif result == "empty":
        cprint("  RESULT: NO PERSON -> DELETE CANDIDATE",
               C.BRIGHT_RED, bold=True)
    else:
        cprint("  RESULT: Analysis failed -> KEEPING for safety",
               C.YELLOW, bold=True)
```

### 3. Register the mode

Add one entry to `MODES` in `src/cli.py`:

```python
    "5": {
        "name": "Bag detection",
        "description": "Keep clips containing a person with a bag.",
        "pipeline_fn": check_video_bag,
        "classify_fn": _classify_bag,
        "print_result": _print_bag_result,
        "frame_config": FRAME_CONFIG_GENDER,   # reuse a config, or add one
        "needs_qwen": True,                    # does this mode use Qwen?
        "needs_target": False,                 # does this mode need reference photos?
    },
```

The two flags (`needs_qwen`, `needs_target`) drive the menu behavior
and the precondition checks in `main()`. Nothing else in `cli.py`
needs to change — the menu, batch loop, logging, and JSON summary all
pick up the new mode automatically.

---

## Adding a new detector

The `detectors\` folder is designed for extension. To add, say, car
detection as a *pre-filter* alongside YOLO person detection:

1. Copy `src/detectors/person.py` to `src/detectors/car.py`
2. Change `PERSON_CLASS_ID` to the COCO car class ID (`2`)
3. Rename `yolo_detect_person` to `yolo_detect_car`
4. Import and call the new function in `src/pipeline.py`

Note: YOLOv8n already detects cars in the same forward pass — you don't
need a second model, just a different class ID filter on the existing
result.

---

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `ERROR: Cannot reach LM Studio` | Start the server in LM Studio's Local Server tab. Modes 1-3 need it; mode 4 doesn't. |
| `ERROR: Required model not loaded` | Load the vision model specified in `config/settings.py` |
| `ERROR: Could not find yolov8n.pt` | Place the file in `models\` or next to the script |
| YOLO prints "Downloading..." every run | The model isn't in a resolved path; check `models\yolov8n.pt` |
| `CUDA: False` from torch check | Reinstall PyTorch with CUDA support |
| `pip` fails with "Unable to create process" | The venv was moved. Use `python -m pip install ...` instead of `pip install ...`. |
| `ImportError: cannot import name 'REFERENCE_DET_SIZE'` | Both `FACE_DET_SIZE` and `REFERENCE_DET_SIZE` must exist in `config/settings.py` — check for an accidental overwrite |
| `insightface` fails to install on Python 3.13 | Try `python -m pip install insightface --only-binary=:all:`. If no wheel exists, use Python 3.11 or 3.12. |
| Mode 4 first run hangs on "Downloading buffalo_l" | Firewall blocking GitHub. Check `~/.insightface/models/buffalo_l/`; delete and retry if empty. |
| Qwen times > 5 s per frame | Check LM Studio's GPU offload settings and quantization |
| Frames are extremely slow (>1 s each) | Modes 1-3: check `FRAME_CONFIG_*.width`. Mode 4 is inherently slow at 1920px — expected. |
| Mode 4 much slower than 5 min for 60 videos | Unload Qwen in LM Studio first; YOLO and Qwen compete for GPU time. |
| Logs directory empty after a run | Check `LOG_TO_FILE = True` in `config/settings.py` |
| JSON summary shows 0 tokens | The LM Studio build may not include `usage` in responses |
| "Unknown choice" in the menu | Only `1`, `2`, `3`, `4`, `d`, `q` are valid |
| Wrong folder remembered | Delete `logs\last_folder\.last_folder` to reset |
| Hair matches are all false positives | The target's hair color is too common in your footage. Hair is a per-target tool — it works when the target's hair is distinctive. |
| Reference photos drop from the target embedding | Check the startup diagnostic — a face below `MIN_FACE_SIZE_PX` or too blurred will be skipped. Replace the low-similarity photos. |

---

## Performance notes

On a mid-range laptop GPU (e.g. RTX 3070 Laptop, 8 GB VRAM, i7-12650H):

- YOLO at 512px: **~30-40 ms per frame**
- YOLO at 768px: **~35-50 ms per frame**
- YOLO at 1920px: **~35-50 ms per frame** (steady state; 1-2 s warm-up
  on frame 1)
- Qwen Q4_K_M at 512px: **~2.2-2.7 s per frame**
  - Person mode (1 output token): ~2.2 s
  - Gender modes (3 output tokens): ~2.5-2.7 s
- InsightFace face detect + embed at 1024px (CPU): **~200-400 ms per
  person crop** (only runs on frames where YOLO found a person)
- Hair HSV analysis (CPU): **~5 ms per person crop**

### Person mode (early-return)

- **~58 VLM calls** for an 86-video batch (~190 frames extracted)
- **~4 minutes total**
- Token usage: ~13,000 tokens
- Two-stage design saves 3-5× wall-clock versus running Qwen on every
  frame, with no measurable accuracy loss for CCTV person detection

### Gender modes (any-target-wins)

The gender modes cannot short-circuit on the *opposite* gender, so
male-only and female-only videos trigger **many more Qwen calls** than
person mode would. On the same 86-video batch:

- **~120-200 VLM calls** (2-4× more than person mode)
- **~8-10 minutes total**
- Token usage: ~33,000-54,000 tokens
- The extra cost is the price of correctness: person mode would have
  wrongly deleted a video where the target appeared late, whereas
  gender modes correctly scan every frame

If a gender-mode batch is too slow, two levers:

1. Lower `FRAME_CONFIG_GENDER["max_frames"]` from 16 to 12 — roughly
   25% fewer worst-case calls, at some cost in frame coverage
2. Swap to `qwen2.5-vl-3b` (untested) — should roughly halve per-call
   latency

The token count itself is not a meaningful cost driver for local
inference. Vision-encoder overhead dominates per-call latency, and it
does not scale with prompt length.

### Target mode (face + hair)

Measured on 60 videos / 8-110 batch (~12 reference photos):

- **~340 seconds total** (~5.7 min) — YOLO + InsightFace + hair analysis
- 118 faces detected across the batch
- **16 face matches + 15 hair matches = 31 flags**
- ~90% precision (28/31 correct target; 3 false positives)
- ~48% recall on target-present videos (28 of ~58 caught)
- **Zero LM Studio / Qwen usage** — mode 4 runs entirely on YOLO
  (GPU) + InsightFace + hair (CPU)

Performance notes:
- YOLO at 1920px runs ~170 ms/frame when Qwen is also loaded — unload
  Qwen in LM Studio before a mode-4 batch for ~30% speedup.
- InsightFace face work is the CPU bottleneck on distant/small faces;
  a typical batch runs at 200-400 ms per detected person crop.
- Hair analysis adds only ~5 ms per crop — negligible.
- The first mode-4 run downloads `buffalo_l` (~280 MB) once, then
  loads from cache in ~2-3 seconds per subsequent session.

---

## Roadmap

Ideas under consideration, in rough order of expected value:

- **ReID fallback (body-based)** — when faces and hair both fail, use
  a person-re-identification embedding (OSNet, TorchReID) to match on
  body appearance. Best when the target wears consistent clothing;
  doesn't help with wardrobe changes. Adds a new model on CPU.
- **Face-recognition threshold tuning** — sweep the size-scaled
  threshold on a labeled sample to pick the exact operating point
  between recall and precision for a specific footage batch.
- **Car detection** — extend the mode registry with car-specific
  keep/delete policies. YOLOv8n already detects cars, so this is a
  new detector wrapper, not a new model.
- **Three-stage pipeline** — add a tiny binary classifier between YOLO
  and Qwen for very large batches (>500 videos), to skip Qwen on
  frames that are obviously not the target class.

**Deliberately not planned:** deletion based on mode-4 flags. Face and
hair matching are triage signals, not deletion-grade evidence. Mode 4
stays flag-only.

---

## License

Personal project. No warranty. Verify results before relying on them
for any decision that involves deleting data.