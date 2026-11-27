# NVR Vision AI — CCTV Video Analysis Pipeline

A local-only, enterprise-grade CCTV analysis system that combines YOLO (object detection), Qwen VLMs (vision-language confirmation), and InsightFace (face recognition) to monitor Dahua NVRs in real time, process local video batches, and generate AI-driven security alerts.

Everything runs on your machine. No cloud services, no API keys, and no external network calls (other than local NVR API endpoints and LM Studio on `localhost`).

---

## Table of Contents

- [Core Features](#core-features)
- [Architecture & Project Structure](#architecture--project-structure)
- [How It Works](#how-it-works)
- [Prerequisites & Installation](#prerequisites--installation)
- [Usage Guide](#usage-guide)
- [Configuration Reference](#configuration-reference)
- [Logs & Outputs](#logs--outputs)
- [Troubleshooting](#troubleshooting)
- [Safety Philosophy](#safety-philosophy)

---

## Core Features

- **24/7 Live NVR Monitoring**: Connects to 32+ channel Dahua NVRs. Uses the NVR's native motion detection API to trigger AI snapshots, minimizing network bandwidth and GPU usage.
- **Seven-Tab Dashboard**: A Streamlit interface for batch runs, live RTSP viewing, motion alerts, recorded-clip playback, single-video inspection, crop galleries, and historical run analytics.
- **6 Batch Processing Modes**: Person (YOLO+VLM), Person (YOLO-only), Male, Female, Face Recognition (YOLO+ArcFace), and Face Capture.
- **Real Batch Cancellation**: The dashboard's `TERMINATE/ABORT` button sets a cancellation event that the pipelines check between frames and videos. The current video is left untouched and the partial run is saved with `"cancelled": true`.
- **Runtime VLM Switching**: Pick `Qwen2.5-VL-3B-Instruct` or `Qwen2.5-VL-7B-Instruct` from the dashboard sidebar (or change `LM_STUDIO_MODEL`). The model ID is read at call time, so no restart is needed.
- **NVR Playback Workflow**: Search a Dahua channel by date and time window, download recorded clips, convert them to MP4, preview them, and run any batch mode on the result — all without leaving the dashboard.
- **Two-Stage VLM Pipeline**: YOLO pre-filters frames, and Qwen confirms complex queries, saving expensive vision-token generation for frames that actually contain people.
- **Face Recognition (Mode 5)**: Uses InsightFace ArcFace for high-confidence face matching and HSV color analysis for medium-confidence hair matching. Flag-only; the hair tier is disabled by default (`HAIR_MATCH_THRESHOLD = 1.01`), while `hair_stats.csv` logging stays active.

---

## Architecture & Project Structure

```text
NVR-Vision-AI/
│
├── dashboard/
│   └── app.py                     # Streamlit dashboard: 7 tabs, batch worker, playback UI
│
├── services/
│   ├── background_ai.py           # 24/7 motion-triggered AI worker service
│   ├── face_db.py                 # Known-faces database build/load (reference photos)
│   └── nvr_playback.py            # Dahua recorded-clip search, download, and MP4 conversion
│
├── scripts/                       # Diagnostic tools for debugging
│   ├── live_monitor.py            # Standalone OpenCV RTSP viewer
│   └── motion_listener.py         # Raw Dahua NVR API tester
│
├── src/                           # Core Python package
│   ├── __init__.py
│   ├── analytics.py               # Stats tracking for batch runs
│   ├── banner.py                  # Terminal colors and ASCII banners
│   ├── cli.py                     # Terminal CLI + shared batch runner/mode registry
│   ├── face.py                    # InsightFace/YOLOv8-Face wrapper (load, embed, match)
│   ├── hair.py                    # HSV hue extraction + matching
│   ├── logging_setup.py           # Per-run log + JSON writer
│   ├── pipeline.py                # Core batch mode implementations
│   ├── run_config.py              # RunConfig: callbacks, cancellation, runtime overrides
│   ├── video.py                   # ffprobe + frame streaming for batch
│   ├── vlm.py                     # Qwen VLM API calls + LM Studio status/model checks
│   └── detectors/
│       ├── __init__.py
│       └── person.py              # YOLO person detection wrapper
│
├── config/
│   ├── __init__.py
│   └── settings.py                # Central configuration (thresholds, paths)
│
├── assets/
│   └── logo.png                   # UI branding logo
│
├── models/                        # Weights (git-ignored)
│   ├── yolov8m.pt                 # Person detector (default)
│   └── yolov8m-face.pt            # Face detector (default for Modes 5 and F)
│
├── logs/                          # (git-ignored) All generated outputs
│   ├── alerts/                    # Live AI motion snapshots + live frames + console log
│   ├── person_matches/            # Mode 1 human crops, one run folder each
│   ├── yolo_person_matches/       # Mode 2 human crops, one run folder each
│   ├── face_captures/             # Mode F face crops, one run folder each
│   ├── matches/                   # Mode 5 target/hair crops + hair_stats.csv
│   ├── playback/                  # Downloaded NVR clips, MP4s, and playback analysis crops
│   ├── run_logs/                  # Batch processing .log and .json files
│   └── last_folder/               # Remembers last used directory
│
├── .env.example                   # NVR credentials template
├── .gitignore
├── requirements.txt
├── start.ps1                      # Quick launcher script
└── README.md
```

`src/run_config.py` defines the shared `RunConfig` dataclass used by dashboard-driven runs. It carries the log callback, preview-frame callback, cancellation event, effective delete mode, and crop JPEG quality. The CLI passes `run_config=None`, so its defaults are unchanged.

---

## How It Works

### The Background AI Service

Instead of streaming 64 cameras 24/7 (which would melt your CPU and saturate your Wi-Fi), this service uses **Event-Driven Architecture**.

1. It connects to your Dahua NVR via the `/cgi-bin/eventManager.cgi` API. Credentials are read from `.env` through `python-dotenv`.
2. It listens silently for `VideoMotion` events.
3. When motion is triggered on (for example) Channel 12, it instantly hits the `/cgi-bin/snapshot.cgi` API to grab a high-res JPEG.
4. It runs YOLO. If YOLO finds a person, it first checks the known-faces database (when loaded). A confident match saves `logs/alerts/KNOWN_<name>_...jpg` and skips Qwen.
5. Unknown people go to Qwen for final confirmation. If confirmed, the frame is saved as `logs/alerts/UNKNOWN_...jpg`.
6. If LM Studio is offline or times out, the frame is still saved as `UNKNOWN_*_vlm_error.jpg` (fail-safe) rather than silently dropped.

### Live NVR Dashboard

Uses `streamlit-webrtc` to pipe RTSP video directly from the NVR to your browser. It runs YOLO on the frames in the background and draws bounding boxes in real time. An optional known-face overlay labels recognized people.

Note: Qwen is skipped here because it is too slow for 25 FPS video.

### Batch Processing Modes

| Key | Mode | What it does |
| :--- | :--- | :--- |
| `1` | Person detection (YOLO + VLM) | YOLO finds people; Qwen confirms. Keeps a clip if any human is confirmed. Deletes empty clips when delete mode is ON. Saves human crops. |
| `2` | Person detection (YOLO only) | Keeps clips containing any YOLO person. No LM Studio required, faster than Mode 1, but subject to YOLO false positives. Saves human crops. |
| `3` | Male detection | YOLO + Qwen. Keeps clips containing a male; deletes female-only and empty clips when delete mode is ON. |
| `4` | Female detection | YOLO + Qwen. Keeps clips containing a female; deletes male-only and empty clips when delete mode is ON. Mixed-gender frames are kept as a fail-safe. |
| `5` | Face recognition (YOLO + ArcFace) | YOLO person detection + YOLOv8-Face + ArcFace against the known-faces database. Flag-only; never deletes. Saves match crops and `hair_stats.csv`. |
| `F` | Face Capture (YOLOv8-Face) | Runs YOLOv8-Face on full frames and saves every detected face crop for later filing into `targets/`. Capture-only; never deletes. |

Note: hair matching is **disabled by default** (`HAIR_MATCH_THRESHOLD = 1.01` makes the tier unreachable); only `hair_stats.csv` logging runs. Modes 5 and F never delete regardless of `DELETE_FILES`.

---

## Prerequisites & Installation

### Requirements

- **OS**: Windows 10/11 (Linux/macOS supported with minor path tweaks).
- **Python**: 3.10 - 3.12.
- **FFmpeg**: Must be on your system PATH ([Download here](https://www.gyan.dev/ffmpeg/builds/)). The batch inspector reports a clean error if `ffmpeg`/`ffprobe` is missing.
- **LM Studio**: Required for Qwen VLM modes ([Download here](https://lmstudio.ai/)).
- **NVR**: Dahua or Amcrest NVR with RTSP and CGI API enabled.

### Setup Steps

1. **Clone the repository:**

   ```powershell
   git clone https://github.com/yourusername/NVR-Vision-AI.git
   cd NVR-Vision-AI
   ```

2. **Create a virtual environment:**

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. **Configure NVR credentials:**

   ```powershell
   Copy-Item .env.example .env
   ```

   Fill in `NVR1_IP`, `NVR1_USER`, `NVR1_PASS` (and optionally `NVR2_*`). See [NVR Integration](#nvr-integration-background-ai--playback).

5. **Download Models:**
   - Place `yolov8m.pt` and `yolov8m-face.pt` into the `models/` folder (or change `YOLO_MODEL_NAME` / `FACE_YOLO_MODEL_NAME`).
   - InsightFace will automatically download `buffalo_l` (~280 MB) on the first Mode 5 run.

6. **Start LM Studio:**
   - Load `Qwen2.5-VL-3B-Instruct` (or 7B).
   - Start the Local Server on port `1234`.

---

## Usage Guide

### Quick Launcher

```powershell
.\start.ps1
```

This launches an interactive menu to start either the Terminal CLI or the Streamlit Dashboard.

### The Visual Dashboard (Recommended)

```powershell
streamlit run dashboard/app.py
```

Open your browser to `http://localhost:8501`.

**Dashboard Tabs:**

1. **RUN BATCH** — Select a folder, choose one of the six modes in the sidebar, and run the batch in a background worker. Live KPIs show videos/frames processed, YOLO and VLM/ArcFace speed, and recognition-cache hit rate. The live frame panel shows exactly what the pipeline is analyzing.
   - `EXECUTE BATCH` starts a run.
   - `TERMINATE/ABORT` requests cancellation. The pipeline stops after the current frame, leaves the in-flight video untouched, and still writes its partial `.log` and `.json` (with `"cancelled": true`).
   - Runs are written to `logs/run_logs/` by the dashboard itself, so they appear in GALLERY and HISTORY immediately.

2. **LIVE NVR** — Select NVR 1 or 2 and a channel (1-32), then start the WebRTC stream. YOLO boxes are drawn live. The optional face-recognition overlay labels known people and degrades to person-only detection if the face DB or weights are unavailable.

3. **AI ALERTS** — Start or stop the 24/7 motion listener, read its live console, auto-clean `logs/alerts/live/` frames older than 10 seconds, and browse confirmed/KNOWN/UNKNOWN motion alerts. The monitor refreshes through a scoped Streamlit fragment instead of rerunning the whole page.

4. **PLAYBACK** — Search recorded Dahua clips by NVR, channel, date, and an optional `HH:MM`–`HH:MM` window. Download one clip or all filtered clips, convert them to MP4 under `logs/playback/`, preview them in the browser, then run any of the six batch modes on the downloaded clip. Playback analysis writes evidence to `logs/playback/matches/` and never deletes recordings.

5. **INSPECTOR** — Pick a video from the RUN BATCH folder, preview it, and stream sampled frames through YOLO frame by frame. The frame plan uses the active mode's width/interval. Unreadable files or a missing `ffprobe` are reported in the UI instead of raising a traceback.

6. **GALLERY** — Browse the selected run's JSON summary, classification buckets, saved person/face snapshots, and `hair_stats.csv` telemetry. Modes 3 and 4 intentionally save no person crops and show a clear empty state.

7. **HISTORY** — Table of every run JSON in `logs/run_logs/`: start time, mode, folder, video count, wall time, model, frame counts, token usage, and delete mode. Select a run to read its full console log.

### The Terminal CLI (Legacy)

```powershell
python -m src.cli
```

The CLI exposes the same six modes, confirmation prompts, dry-run/live-delete behavior, per-run logs, and JSON summaries.

---

## Configuration Reference

All batch AI tunables live in `config/settings.py`.
NVR credentials are **not** hardcoded; they are loaded from `.env` with `python-dotenv` by the dashboard, `services/background_ai.py`, and the diagnostic scripts.

### Model Settings (Modes 1, 3, 4)

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `LM_STUDIO_MODEL` | `qwen2.5-vl-3b-instruct` | Startup VLM model ID. |
| `VLM_MODEL_CHOICES` | 3B and 7B entries | Runtime dropdown options in the dashboard. |
| `YOLO_MODEL_NAME` | `yolov8m.pt` | YOLO weights filename. |
| `YOLO_CONF_THRESHOLD` | `0.35` | Minimum YOLO confidence to flag a person. |

The dashboard can switch between `qwen2.5-vl-3b-instruct` and `qwen2.5-vl-7b-instruct` at runtime. `src/vlm.py` reads `settings.LM_STUDIO_MODEL` when it makes a request, so the next frame uses the new model.

### NVR Integration (Background AI & Playback)

Create a `.env` file in the project root:

```dotenv
NVR1_IP=192.168.1.110
NVR1_USER=admin
NVR1_PASS=your_password

NVR2_IP=192.168.1.111
NVR2_USER=admin
NVR2_PASS=your_password
```

- The background service reads these keys into `NVR_CREDENTIALS` at import time. Missing IPs are dropped, so one NVR is valid.
- The PLAYBACK tab reads the same keys directly and disables searching when an endpoint is incomplete.
- The LIVE NVR tab builds its RTSP URL from these keys and URL-encodes `@` in the password to `%40`.
- Restart the background service after changing `.env`; the dashboard picks up changes on its next rerun.

### Frame Sampling (Batch Processing)

Different modes have different resolution and density needs:

| Mode | Config | Width | Interval |
| :--- | :--- | :--- | :--- |
| 1 - Person (YOLO+Qwen) | `FRAME_CONFIG_PERSON` | 1024px | 3s |
| 2 - Person (YOLO only) | `FRAME_CONFIG_PERSON` | 1024px | 3s |
| 3, 4 - Male/Female | `FRAME_CONFIG_GENDER` | 768px | 4s |
| 5, F - Face modes | `FRAME_CONFIG_FACE` | 1920px | 2s |

The dashboard sidebar can override width, interval, min/max frames, and JPEG quality for the current session without editing `settings.py`.

### Face Recognition (Mode 5)

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `FACE_YOLO_MODEL_NAME` | `yolov8m-face.pt` | YOLOv8-Face detector weights. |
| `FACE_YOLO_CONF_THRESHOLD` | `0.35` | Minimum face-detector confidence. |
| `KNOWN_FACE_THRESHOLD` | `0.40` | Flat ArcFace cosine threshold for a known-face match (no size scaling). |
| `RECOGNITION_THROTTLE_FRAMES` | `5` | Max age, in frames (seconds in the background AI), of a cached identity. |
| `FACE_CACHE_DISTANCE_PX` | `500` | Max person-centroid movement that still reuses a cached identity. |
| `HAIR_MATCH_THRESHOLD` | `1.01` | Disables hair flagging (values <= 1.0 would enable the currently unreachable tier). |
| `HAIR_LOG_ENABLED` | `True` | Writes `hair_stats.csv` telemetry even while hair flagging is disabled. |

The known-faces database is built from `targets/<person_name>/` photos and stored at `logs/faces_db.pkl`. Use **REBUILD FACE DATABASE** in the dashboard sidebar after adding photos or changing face weights.

---

## Logs & Outputs

All generated content is under `logs/` (git-ignored):

- `logs/alerts/` — Background AI evidence.
  - `KNOWN_<name>_<nvr>_Ch<channel>_<timestamp>.jpg` — confirmed known-face alerts.
  - `UNKNOWN_<nvr>_Ch<channel>_<timestamp>.jpg` — Qwen-confirmed unknown-person alerts.
  - `UNKNOWN_<nvr>_Ch<channel>_<timestamp>_vlm_error.jpg` — saved when LM Studio is offline or times out (fail-safe evidence, not a confirmed detection).
  - `background_ai_console.log` — service stdout/stderr, truncated on each dashboard start.
- `logs/alerts/live/frame_*.jpg` — the latest frames the background AI is inspecting. Frames older than 10 seconds are deleted automatically unless the service is started with `--no-clean`.
- `logs/person_matches/run_<timestamp>/` — Mode 1 human crops.
- `logs/yolo_person_matches/run_<timestamp>/` — Mode 2 human crops.
- `logs/face_captures/run_<timestamp>/` — Mode F face crops.
- `logs/matches/run_<timestamp>/` — Mode 5 target/hair crops and `hair_stats.csv`.
- `logs/playback/` — Downloaded `.dav` clips, converted `.mp4` files, and `playback/matches/mode<key>_<timestamp>/` analysis crops.
- `logs/run_logs/run_<timestamp>.log` — terminal transcript for a batch run.
- `logs/run_logs/run_<timestamp>.json` — structured summary: mode, folder, video count, timings, token usage, buckets, `delete_mode`, `cancelled`.
- `logs/last_folder/.last_folder` — remembered batch folder.
- `logs/faces_db.pkl` — known-faces database (build/load only; nothing else writes it).

---

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `ImportError: cannot import name 'check_video_person'` | You have a circular import or ran the script from the wrong directory. Ensure you run `streamlit run dashboard/app.py` from the project root. |
| `ERROR: Cannot reach LM Studio` | Start the server in LM Studio's Local Server tab. Modes 1, 3 and 4 need it; Modes 2, 5 and F do not. |
| `Cannot start: LM Studio is not ready` | Load the model selected in the sidebar (3B or 7B), or pick a model that is actually loaded. |
| Video feed doesn't appear in Live Feed | Make sure the WebRTC browser prompt for webcam access is accepted. (The dashboard ignores the webcam feed and replaces it with the NVR stream.) |
| NVR returns "Stream timeout" | Ensure TCP is forced (handled automatically in `app.py` via `OPENCV_FFMPEG_CAPTURE_OPTIONS`). |
| Password fails in RTSP URL | Passwords with `@` symbols must be URL-encoded to `%40`. The dashboard handles this; standalone scripts may not. |
| Motion events aren't triggering | Ensure motion detection is enabled in the NVR web UI (Event -> Video Detect -> Motion Detection). |
| PLAYBACK search returns nothing | Check `.env` has `NVR1_*`/`NVR2_*`, the channel exists, and the date/time window overlaps recorded footage. Times are laptop-local. |
| Playback download fails | Verify the NVR CGI user can read `playback.cgi`/`recordFinder.cgi` and that `ffmpeg` is on PATH for `.dav` conversion. |
| `ffmpeg`/`ffprobe` not found | Install FFmpeg and reopen the terminal so PATH is refreshed. The INSPECTOR and batch runner now fail with a clear message instead of crashing mid-run. |
| Qwen response is slow (>5s) | Switch the sidebar VLM to the 3B model or lower `VLM_MAX_TOKENS` in settings. |
| Mode 5 finds no faces | Confirm `models/yolov8m-face.pt` exists, the DB has people, and the crop quality is adequate. Distant faces below `MIN_FACE_SIZE_PX` are unreliable. |

---

## Safety Philosophy

- **Mode 5 is Flag-Only**: Face recognition never deletes files; it only flags them for human review. Mode F (Face Capture) only writes crops.
- **Deletion Only in Modes 1-4**: `DELETE_FILES` can remove videos only in Modes 1-4, and only for the buckets those modes classify as removable. Modes 5 and F are always non-destructive, and their run JSON records `delete_mode: false`.
- **Fail-Safe Defaults**: If the VLM crashes, times out, or fails to respond, the batch keeps the video (never deletes it). The background service keeps the evidence as `UNKNOWN_*_vlm_error.jpg` instead of dropping the alert. The partial video from a cancelled run is never classified or deleted.
- **Session-Only Deletion**: The dashboard's `DELETE_FILES` toggle is initialized from `settings.DELETE_FILES` per browser session and never carries across sessions or tabs. The CLI snapshots its own `_STARTUP_DELETE_FILES` on launch. You cannot accidentally inherit a "delete enabled" state from another session.
- **No Silent Deletion on Playback**: PLAYBACK analysis never deletes NVR recordings; it only downloads and writes evidence under `logs/playback/`.

---

## License

Personal project. No warranty. Verify results before relying on them for any decision that involves deleting data.
