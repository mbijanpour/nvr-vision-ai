```markdown
# Umbrella Security Solutions — CCTV Human Detection

A local-only pipeline that scans a folder of CCTV videos and decides
which ones to keep and which to delete, based on **what the videos
contain**. Three detection modes are available:

1. **Person detection** — keep clips with any human
2. **Female detection** — keep clips containing a female
3. **Male detection** — keep clips containing a male

Everything runs on your machine. No cloud, no API keys, no external
services. The only external network call is a one-time YOLO model
download if `models/yolov8n.pt` is missing.

---

## How it works

Every mode is **two-stage**:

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

---

## Requirements

- **Windows 10/11** (the pipeline also works on macOS/Linux with minor
  path adjustments)
- **Python 3.10+**
- **ffmpeg** and **ffprobe** on `PATH`
  - Windows build: https://www.gyan.dev/ffmpeg/builds/
- **LM Studio** with a vision model loaded
  - Download: https://lmstudio.ai/
  - Recommended model: `qwen2.5-vl-7b-instruct` (Q4_K_M quantization)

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
pip install -r requirements.txt
```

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

### 5. Start LM Studio

1. Open LM Studio
2. Load the Qwen2.5-VL-7B model
3. Go to the **Local Server** tab
4. Click **Start Server** (default port 1234)

Verify the server responds:

```powershell
curl.exe http://localhost:1234/v1/models
```

You should see JSON listing your loaded model.

---

## Usage

### Quick launcher

```powershell
.\start.ps1
```

Optional: pass a folder path to pre-fill it in the menu:

```powershell
.\start.ps1 "D:\path\to\videos"
```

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
  YOLO model  : yolov8n.pt

  Modes:
  [1] Person detection
        Keep clips containing any human. Delete empty clips.
  [2] Female detection
        Keep clips containing a female. Delete male-only and empty.
  [3] Male detection
        Keep clips containing a male. Delete female-only and empty.

  [d] Toggle delete mode
  [q] Quit

  Select:
```

Pick a mode, enter a folder (or press Enter to reuse the last one),
confirm, and the batch runs. When it finishes, you're back at the menu.
Run as many batches as you like without restarting the script.

### Delete mode toggle `[d]`

**Delete mode is session-only.** It starts from the `DELETE_FILES`
setting in `config/settings.py` on every fresh launch, and any toggle
via `[d]` disappears the moment you exit. You cannot accidentally
carry a "delete enabled" state into a new session. This is deliberate.

### What you'll see during a batch

1. A run header showing mode, folder, video count, and delete status
2. Per-video results: each frame's YOLO verdict, then Qwen's answer
   for flagged frames
3. A grouped summary: kept, deleted (or would-delete), failed
4. Performance analytics: YOLO vs Qwen timing and token usage

---

## Safety

**By default, no files are deleted.** Every fresh launch begins in
dry-run mode, no matter what happened in the previous session.

The delete toggle in the menu `[d]` enables real deletion for the
*current session only*. It reverts to the safe default as soon as you
quit.

**Before enabling deletion**, run the pipeline on a full batch in
dry-run mode and manually spot-check the "WOULD DELETE" list against
the actual videos. Then enable deletion on a small, recoverable batch
first.

Any failure during analysis (LM Studio down, ffmpeg error, image decode
error) causes the video to be **kept**, never deleted. Ambiguous
gender results are also treated as "keep". It's always safer to keep a
file than to lose footage the pipeline couldn't analyze.

---

## Configuration

All tunables live in `config/settings.py`.

### Model settings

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

### Frame sampling

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `FRAME_INTERVAL_SECONDS` | `7` | Target seconds between sampled frames |
| `MIN_FRAMES` | `4` | Minimum frames per video |
| `MAX_FRAMES` | `12` | Maximum frames per video |
| `FRAME_WIDTH` | `512` | Downscale width for both models |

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

Every run writes two files to `logs\`:

```
logs\
├── run_20261021_143022.log      Full terminal output, ANSI-stripped
└── run_20261021_143022.json     Machine-readable run summary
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
- `mode` — the mode name ("Person detection", "Female detection", etc.)
- `folder`, `total_videos`, `delete_mode`
- `buckets` — grouped results (`kept`, `deleted_male`, `deleted_empty`, `failed`, etc.)
- `wall_clock_seconds` — total time
- `yolo` — frames analyzed, seconds
- `qwen` — frames analyzed, seconds, **and token usage**:
  - `prompt_tokens`, `completion_tokens`, `total_tokens`

Load it in a script to compare runs across weeks:

```python
import json
from pathlib import Path

runs = [json.loads(p.read_text()) for p in Path("logs").glob("run_*.json")]
for r in runs:
    print(r["started_at"], r["mode"], r["buckets"].get("kept", []))

total_tokens = sum(r["qwen"]["total_tokens"] for r in runs)
print(f"Total tokens across {len(runs)} runs: {total_tokens}")
```

### Token usage in the terminal

At the end of every run, the analytics block includes:

```
--- Token usage ---
Prompt tokens           : 12934
Completion tokens       : 58
Total tokens            : 12992
Avg per call            : 223 prompt + 1.0 completion
```

Vision tokens dominate the prompt count (~186 per frame). The text
prompt is only ~37–90 tokens on top. Shortening the prompt won't help
much; lowering `FRAME_WIDTH` will.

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
├── logs\                           Per-run log + JSON files (git-ignored)
├── archive\                        Old scripts, kept locally
└── src\
    ├── __init__.py
    ├── analytics.py                Stats class (counters + token totals)
    ├── banner.py                   Colors + ASCII banner + cprint (logs to file)
    ├── cli.py                      Menu-driven entry point
    ├── logging_setup.py            Per-run log + JSON writer
    ├── pipeline.py                 Three modes: person, female, male
    ├── video.py                    ffprobe + frame streaming
    ├── vlm.py                      Qwen calls + LM Studio preflight
    └── detectors\
        ├── __init__.py
        └── person.py               YOLO person detection
```

---

## Adding a new mode

The mode registry in `src/cli.py` makes adding modes straightforward.
To add, say, face recognition:

### 1. Write the pipeline function

In `src/pipeline.py`, add a function with a consistent signature:

```python
def check_video_target(video_path, yolo_model):
    """
    Returns one of: "target_found", "no_target", "empty", None.
    """
    ...
```

### 2. Write the classify + print helpers

In `src/cli.py`:

```python
def _classify_target(result):
    """Target mode: target_found=keep, no_target/empty=delete, None=failed."""
    if result == "target_found":
        return ("kept", False)
    if result == "no_target":
        return ("deleted_no_target", True)
    if result == "empty":
        return ("deleted_empty", True)
    return ("failed", False)


def _print_target_result(result, bucket, is_delete):
    if result == "target_found":
        cprint("  RESULT: TARGET FOUND -> KEEP", C.BRIGHT_GREEN, bold=True)
    elif result == "no_target":
        cprint("  RESULT: NO TARGET -> DELETE CANDIDATE",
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
    "4": {
        "name": "Target face recognition",
        "description": "Keep clips containing a specific target person.",
        "pipeline_fn": check_video_target,
        "classify_fn": _classify_target,
        "print_result": _print_target_result,
    },
```

Nothing else in `cli.py` needs to change. The menu, batch loop,
logging, and JSON summary all pick up the new mode automatically.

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
result. See the roadmap for how to combine multiple detectors into one
pass.

---

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `ERROR: Cannot reach LM Studio` | Start the server in LM Studio's Local Server tab |
| `ERROR: Required model not loaded` | Load the vision model specified in `config/settings.py` |
| `ERROR: Could not find yolov8n.pt` | Place the file in `models\` or next to the script |
| YOLO prints "Downloading..." every run | The model isn't in a resolved path; check `models\yolov8n.pt` |
| `CUDA: False` from torch check | Reinstall PyTorch with CUDA support |
| Qwen times > 5 s per frame | Check LM Studio's GPU offload settings and quantization |
| Frames are extremely slow (>1 s each) | Ensure `FRAME_WIDTH = 512` in settings; check GPU is being used |
| Logs directory empty after a run | Check `LOG_TO_FILE = True` in `config/settings.py` |
| JSON summary shows 0 tokens | The LM Studio build may not include `usage` in responses |
| "Unknown choice" in the menu | Only `1`, `2`, `3`, `d`, `q` are valid |
| Wrong folder remembered | Delete `logs\.last_folder` to reset |

---

## Performance notes

On a mid-range laptop GPU (e.g. RTX 3070 Laptop, 8 GB VRAM):

- YOLO steady state: **~30–40 ms per frame**
- Qwen Q4_K_M at 512px: **~2.2–2.7 s per frame**
  - Person mode (1 output token): ~2.2 s
  - Gender modes (3 output tokens): ~2.5–2.7 s

### Person mode (early-return)

- **~58 VLM calls** for an 86-video batch (~190 frames extracted)
- **~4 minutes total**
- Token usage: ~13,000 tokens
- Two-stage design saves 3–5× wall-clock versus running Qwen on every
  frame, with no measurable accuracy loss for CCTV person detection

### Gender modes (any-target-wins)

The gender modes cannot short-circuit on the *opposite* gender, so
male-only and female-only videos trigger **many more Qwen calls** than
person mode would. On the same 86-video batch:

- **~120–200 VLM calls** (2–4× more than person mode)
- **~8–10 minutes total**
- Token usage: ~33,000–54,000 tokens
- The extra cost is the price of correctness: person mode would have
  wrongly deleted a video where the target appeared late, whereas
  gender modes correctly scan every frame

If a gender-mode batch is too slow, two levers:

1. Lower `MAX_FRAMES` from 12 to 8 — roughly 33% fewer worst-case
   calls, at some cost in frame coverage
2. Swap to `qwen2.5-vl-3b` (untested) — should roughly halve per-call
   latency

The token count itself is not a meaningful cost driver for local
inference. Vision-encoder overhead dominates per-call latency, and it
does not scale with prompt length.

---

## Roadmap

Features planned for future versions:

- **Face detection** — add a face-detection stage between YOLO and Qwen
  to count faces and skip Qwen calls when no face is detected
- **Face recognition** — accept reference photos in `targets/` and
  match against them during processing
- **Car detection** — extend the mode registry with car-specific
  keep/delete policies
- **Three-stage pipeline** — add a tiny binary classifier between YOLO
  and Qwen for very large batches

---

## License

Personal project. No warranty. Verify results before relying on them
for any decision that involves deleting data.
```