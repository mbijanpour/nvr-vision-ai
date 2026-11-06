```markdown
# NVR Vision AI — CCTV Video Analysis Pipeline

A local-only, enterprise-grade CCTV analysis system that combines YOLO (object detection), Qwen VLMs (vision-language confirmation), and InsightFace (face recognition) to monitor Dahua NVRs in real-time, process local video batches, and generate AI-driven security alerts.

Everything runs on your machine. No cloud services, no API keys, and no external network calls (other than local NVR API endpoints).

---

## Table of Contents

- [Core Features](#core-features)
- [Architecture \& Project Structure](#architecture--project-structure)
- [How It Works](#how-it-works)
- [Prerequisites \& Installation](#prerequisites--installation)
- [Usage Guide](#usage-guide)
- [Configuration Reference](#configuration-reference)
- [Logs \& Outputs](#logs--outputs)
- [Troubleshooting](#troubleshooting)
- [Safety Philosophy](#safety-philosophy)

---

## Core Features

- **24/7 Live NVR Monitoring**: Connects to 32+ channel Dahua NVRs. Uses the NVR's native motion detection API to trigger AI snapshots, minimizing network bandwidth and GPU usage.
- **Live WebRTC Dashboard**: A Streamlit interface to start/stop the background AI service, view live RTSP streams with bounding boxes, and browse motion alerts.
- **5 Batch Processing Modes**: Sort local folders of CCTV footage based on specific criteria (Person, Female, Male, Target Match, YOLO-only).
- **Two-Stage VLM Pipeline**: YOLO pre-filters frames, and Qwen (3B or 7B) confirms complex queries, saving expensive vision-token generation for frames that actually contain people.
- **Target Match (Face + Hair)**: Uses InsightFace for high-confidence face matching and HSV color analysis for medium-confidence hair matching. Flag-only.

---

## Architecture & Project Structure

```text
NVR-Vision-AI/
│
├── dashboard/
│   └── app.py                     # Streamlit visual dashboard (UI)
│
├── services/
│   └── background_ai.py           # 24/7 motion-triggered AI worker service
│
├── scripts/                       # Diagnostic tools for debugging
│   ├── live_monitor.py            # Standalone OpenCV RTSP viewer
│   └── motion_listener.py         # Raw Dahua NVR API tester
│
├── src/                           # Core Python package
│   ├── __init__.py
│   ├── analytics.py               # Stats tracking for batch runs
│   ├── banner.py                  # Terminal colors and ASCII banners
│   ├── cli.py                     # Legacy terminal interface
│   ├── face.py                    # InsightFace wrapper (load, embed, match)
│   ├── hair.py                    # HSV hue extraction + matching
│   ├── logging_setup.py           # Per-run log + JSON writer
│   ├── pipeline.py                # Core batch mode implementations
│   ├── video.py                   # ffprobe + frame streaming for batch
│   ├── vlm.py                     # Qwen VLM API calls + LM Studio preflight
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
├── models/
│   └── yolov8n.pt                 # YOLO weights (git-ignored)
│
├── logs/                          # (git-ignored) All generated outputs
│   ├── alerts/                    # Live AI motion snapshots
│   ├── matches/                   # Target mode face/hair crops
│   ├── run_logs/                  # Batch processing .log and .json files
│   └── last_folder/               # Remembers last used directory
│
├── .gitignore
├── requirements.txt
├── start.ps1                      # Quick launcher script
└── README.md
```

---

## How It Works

### The Background AI Service

Instead of streaming 64 cameras 24/7 (which would melt your CPU and saturate your Wi-Fi), this service uses **Event-Driven Architecture**.

1. It connects to your Dahua NVR via the `/cgi-bin/eventManager.cgi` API.
2. It listens silently for `VideoMotion` events.
3. When motion is triggered on (for example) Channel 12, it instantly hits the `/cgi-bin/snapshot.cgi` API to grab a high-res JPEG.
4. It runs YOLO. If YOLO finds a person, it passes the snapshot to Qwen for final confirmation.
5. If confirmed, the image is saved to `logs/alerts/`.

### Live NVR Dashboard

Uses `streamlit-webrtc` to pipe RTSP video directly from the NVR to your browser. It runs YOLO on the frames in the background and draws bounding boxes in real-time. 

Note: Qwen is skipped here because it is too slow for 25 FPS video.

### Batch Processing Modes

1. **Person Detection**: YOLO + Qwen (keeps video if *any* human is found).
2. **Female Detection**: YOLO + Qwen (fail-safe: if a mixed-gender group appears, the video is kept).
3. **Male Detection**: YOLO + Qwen (same logic as female).
4. **Target Match**: YOLO + InsightFace + Hair Analysis. Flag-only. Never deletes.
5. **YOLO Person Only**: Fast, no LM Studio required.

---

## Prerequisites & Installation

### Requirements

- **OS**: Windows 10/11 (Linux/macOS supported with minor path tweaks).
- **Python**: 3.10 - 3.12.
- **FFmpeg**: Must be on your system PATH ([Download here](https://www.gyan.dev/ffmpeg/builds/)).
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

4. **Download Models:**
   - Place `yolov8n.pt` into the `models/` folder.
   - InsightFace will automatically download `buffalo_l` (~280 MB) on the first mode-4 run.

5. **Start LM Studio:**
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

- **Run Batch Pipeline**: Processes folders of videos on disk. Supports modes 1-5.
- **Live NVR Feed**: View real-time RTSP streams with YOLO boxes. Select NVR and Channel (1-32).
- **Live AI Alerts**:
  - Click **Start Background AI** to launch the 24/7 motion listener.
  - View the live console logs.
  - Toggle to **Live Frame Inspection** to see what the AI is currently looking at.
  - Browse paginated motion alerts.
- **Results & Crop Gallery**: View saved crops from batch runs.
- **Single-Video Inspector**: Test YOLO frame-by-frame on a single local video.

### The Terminal CLI (Legacy)

```powershell
python -m src.cli
```

---

## Configuration Reference

All batch AI tunables live in `config/settings.py`. 
NVR credentials and IP addresses are located at the top of `services/background_ai.py`.

### Model Settings (Modes 1-3)

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `LM_STUDIO_MODEL` | `qwen2.5-vl-3b-instruct` | Vision model ID. Change to 7B if you want higher accuracy at the cost of speed. |
| `YOLO_MODEL_NAME` | `yolov8n.pt` | YOLO weights filename. |
| `YOLO_CONF_THRESHOLD` | `0.35` | Minimum YOLO confidence to flag a person. |

### NVR Integration (Background AI)

Edit `services/background_ai.py`:

```python
NVR_CREDENTIALS = {
    "192.168.1.110": {"user": "admin", "pass": "your_password"},
    "192.168.1.111": {"user": "admin", "pass": "your_password"}
}
```

Note: If your password contains `@`, the RTSP URL in the dashboard will URL-encode it to `%40` automatically.

### Frame Sampling (Batch Processing)

Different modes have different resolution and density needs:

| Mode | Config | Width | Interval |
| :--- | :--- | :--- | :--- |
| 1 - Person | `FRAME_CONFIG_PERSON` | 1024px | 3s |
| 2, 3 - Gender | `FRAME_CONFIG_GENDER` | 768px | 4s |
| 4 - Target | `FRAME_CONFIG_FACE` | 1920px | 4s |

### Target Mode (Face & Hair)

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `FACE_MATCH_THRESHOLD` | `0.5` | Base cosine threshold for large faces. |
| `SCALE_THRESHOLD_RELIEF` | `0.15` | Lowers the threshold for small faces (25px). |
| `HAIR_MATCH_THRESHOLD` | `1.01` | Disables hair flagging (set to `0.95` to enable). |

---

## Logs & Outputs

- `logs/alerts/`: Contains `.jpg` snapshots of confirmed persons from the Background AI, plus `latest_inspection.jpg` (for the live UI frame) and `background_ai_console.log`.
- `logs/run_logs/`: Contains `.log` (terminal transcript) and `.json` (structured data) for every batch run.
- `logs/matches/`: Contains `.jpg` crops of target matches for Mode 4.
- `logs/gender_person_matches/`: Contains crops for genders if run via the dashboard.

---

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `ImportError: cannot import name 'check_video_person'` | You have a circular import or ran the script from the wrong directory. Ensure you run `streamlit run dashboard/app.py` from the project root. |
| `ERROR: Cannot reach LM Studio` | Start the server in LM Studio's Local Server tab. Modes 1-3 need it; mode 4 doesn't. |
| Video feed doesn't appear in Live Feed | Make sure the WebRTC browser prompt for webcam access is accepted. (The dashboard ignores the webcam feed and replaces it with the NVR stream). |
| NVR returns "Stream timeout" | Ensure TCP is forced (handled automatically in `app.py` via `OPENCV_FFMPEG_CAPTURE_OPTIONS`). |
| Password fails in RTSP URL | Passwords with `@` symbols must be URL-encoded to `%40` in the URL. This is handled in the dashboard but not in the standalone scripts. |
| Motion events aren't triggering | Ensure motion detection is enabled in the NVR web UI (Event -> Video Detect -> Motion Detection). |
| Qwen response is slow (>5s) | Switch `LM_STUDIO_MODEL` to the 3B parameter version or lower `VLM_MAX_TOKENS` in settings. |

---

## Safety Philosophy

- **Mode 4 is Flag-Only**: Target matching never deletes files. It only flags them for human review.
- **Fail-Safe Defaults**: If the VLM crashes, times out, or fails to respond, the video is *kept* (never deleted).
- **Session-Only Deletion**: The `DELETE_FILES` toggle in the dashboard and CLI resets to `False` on every restart. You cannot accidentally carry a "delete enabled" state into a new session.

---

## License

Personal project. No warranty. Verify results before relying on them for any decision that involves deleting data.
```
