# Umbrella Security Solutions — CCTV Human Detection

A local-only pipeline that scans a folder of CCTV videos, decides whether
each one contains a human, and (optionally) deletes the ones that don't.

Everything runs on your machine. No cloud, no API keys, no external
services. The only external network call is a one-time YOLO model
download if `models/yolov8n.pt` is missing.

---

## How it works

The pipeline is **two-stage**:

1. **YOLOv8n** (fast pre-filter) runs on every sampled frame. If it sees
   no person, the frame is discarded immediately.
2. **Qwen2.5-VL-7B** (slow VLM confirmation) runs only on frames YOLO
   flagged. It answers "yes" or "no" to a single question: *is a person
   visible?*

This gives you the speed of a fast detector and the accuracy of a
vision-language model, without paying the VLM cost on empty frames.

Because roughly half of motion-triggered CCTV clips contain no person
(light changes, shadows, pets), the pre-filter eliminates the majority
of expensive VLM calls.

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
cd "D:\Backups CCtv\Umbrella Security Solutions"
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
.\start.ps1 "D:\path\to\videos"
```

### Direct invocation

```powershell
.\venv\Scripts\Activate.ps1
python -m src.cli "D:\path\to\videos"
```

### What you'll see

1. A banner
2. Preflight checks (LM Studio reachable, model loaded)
3. YOLO loading message with the resolved model path
4. Per-video results: each frame's YOLO verdict, then Qwen confirmation
   for flagged frames
5. A summary: how many videos were kept, deleted, or failed
6. Performance analytics: YOLO vs Qwen timing

---

## Safety

**By default, no files are deleted.** The pipeline runs in "dry run" mode
and reports what it *would* delete. To enable real deletion, edit
`config/settings.py`:

```python
DELETE_FILES = True
```

**Before enabling this**, run the pipeline on a full batch in dry-run
mode and manually spot-check the "WOULD DELETE" list against the actual
videos.

Any failure during analysis (LM Studio down, ffmpeg error, image decode
error) causes the video to be **kept**, never deleted. It's always safer
to keep a file than to lose footage the pipeline couldn't analyze.

---

## Configuration

All tunables live in `config/settings.py`:

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `LM_STUDIO_MODEL` | `qwen2.5-vl-7b-instruct` | Vision model ID |
| `LM_STUDIO_URL` | `http://localhost:1234/v1/chat/completions` | Server endpoint |
| `YOLO_MODEL_NAME` | `yolov8n.pt` | YOLO weights filename |
| `YOLO_CONF_THRESHOLD` | `0.5` | Minimum YOLO confidence to flag |
| `FRAME_INTERVAL_SECONDS` | `7` | Target seconds between sampled frames |
| `MIN_FRAMES` | `4` | Minimum frames per video |
| `MAX_FRAMES` | `12` | Maximum frames per video |
| `FRAME_WIDTH` | `512` | Downscale width for both models |
| `DELETE_FILES` | `False` | Master safety switch |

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
├── logs\                           Optional output (git-ignored)
├── archive\                        Old scripts, kept locally
└── src\
    ├── __init__.py
    ├── analytics.py                Stats class
    ├── banner.py                   Colors + ASCII banner
    ├── cli.py                      Entry point
    ├── pipeline.py                 Two-stage video check
    ├── video.py                    ffprobe + frame streaming
    ├── vlm.py                      Qwen calls + LM Studio preflight
    └── detectors\
        ├── __init__.py
        └── person.py               YOLO person detection
```

---

## Adding a new detector

The `detectors\` folder is designed for extension. To add, say, car
detection:

1. Copy `src/detectors/person.py` to `src/detectors/car.py`
2. Change `PERSON_CLASS_ID` to the COCO car class ID (`2`)
3. Rename `yolo_detect_person` to `yolo_detect_car`
4. Import and call the new function in `src/pipeline.py`

Nothing else in the pipeline needs to change.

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

---

## Performance notes

On a mid-range laptop GPU (e.g. RTX 3070 Laptop, 8 GB VRAM):

- YOLO steady state: **~30–40 ms per frame**
- Qwen Q4_K_M at 512px, 1 output token: **~2.2 s per frame**
- An 86-video batch (~190 frames, ~58 VLM calls): **~4 minutes total**

The two-stage design saves roughly 3–5x wall-clock time compared to
running Qwen on every frame, with no measurable accuracy loss for
CCTV-style person detection.

---

## License

Personal project. No warranty. Verify results before relying on them
for any decision that involves deleting data.