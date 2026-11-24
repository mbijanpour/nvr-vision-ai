"""
================================================================================
NVR Vision AI — Streamlit Visual Dashboard (app.py)
================================================================================
Runs alongside the terminal CLI (src/cli.py) without modifying it.
Launch with:
    streamlit run dashboard/app.py
================================================================================
"""

import os
import sys
import csv
import inspect
import io
import json
import re
import shutil
import subprocess
import tempfile
import time
import threading
import base64
from datetime import date, datetime, timedelta
from pathlib import Path

# CRITICAL: Force OpenCV to use TCP instead of UDP for RTSP.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
import av
import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
from dotenv import load_dotenv

# =============================================================================
# PATH FIX & ENVIRONMENT SETUP
# =============================================================================
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

load_dotenv()

import config.settings as settings
from src import analytics, banner, logging_setup, pipeline, video, vlm, face
from src import cli
from src.cli import MODES as MODE_DEFINITIONS
from src.detectors import person as person_detector
from services import nvr_playback
from services.face_db import build_face_database, load_face_database
from src.pipeline import check_video_face_capture

try:
    import torch
except ImportError:
    torch = None

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def safe_image(path_str):
    """Reads image bytes safely, avoiding crashes if the file was deleted mid-render."""
    try:
        p = Path(path_str)
        return p.read_bytes()
    except (FileNotFoundError, PermissionError, OSError):
        return None

def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception:
        return ""

def get_mode_number(mode_str: str) -> str:
    if not mode_str: return "N/A"
    s = str(mode_str).strip()
    if s in ("1", "2", "3", "4", "5"): return s
    if s.upper() == "F": return "F"
    match = re.search(r'\b([1-5])\b', s)
    if match: return match.group(1)
    return s

def mode_label(mode_key: str) -> str:
    meta = MODE_DEFINITIONS.get(mode_key, {})
    return f"Mode {mode_key} — {meta.get('name', 'Unknown mode')}"

def playback_result_message(mode_key: str, result) -> str:
    """Turn a pipeline return value into an operator-facing message."""
    mode_name = MODE_DEFINITIONS.get(mode_key, {}).get("name", f"Mode {mode_key}")
    if mode_key in ("1", "2"):
        if result is True: return f"{mode_name}: person detected."
        if result is False: return f"{mode_name}: no person detected."
        return f"{mode_name}: analysis was ambiguous or failed — no automatic action taken."
    if mode_key == "4":
        if result == "female": return f"{mode_name}: female detected."
        if result == "male": return f"{mode_name}: male detected (opposite of target)."
        if result == "empty": return f"{mode_name}: no person detected."
        return f"{mode_name}: analysis was ambiguous or failed — no automatic action taken."
    if mode_key == "3":
        if result == "male": return f"{mode_name}: male detected."
        if result == "female": return f"{mode_name}: female detected (opposite of target)."
        if result == "empty": return f"{mode_name}: no person detected."
        return f"{mode_name}: analysis was ambiguous or failed — no automatic action taken."
    if mode_key == "5":
        if result == "target_found": return f"{mode_name}: target matched by face."
        if result == "target_found_hair": return f"{mode_name}: target matched by hair color."
        if result == "no_target": return f"{mode_name}: target not found."
        if result == "empty": return f"{mode_name}: no person detected."
        return f"{mode_name}: analysis was ambiguous or failed — no automatic action taken."
    if mode_key == "F":
        if result == "faces_found": return f"{mode_name}: faces captured and saved."
        if result == "empty": return f"{mode_name}: no faces found."
        return f"{mode_name}: analysis was ambiguous or failed — no automatic action taken."
    return f"{mode_name}: result = {result!r}"

def playback_result_is_positive(mode_key: str, result) -> bool:
    if mode_key in ("1", "2"): return result is True
    if mode_key == "4": return result == "female"
    if mode_key == "3": return result == "male"
    if mode_key == "5": return result in ("target_found", "target_found_hair")
    if mode_key == "F": return result == "faces_found"
    return False

def _set_playback_range(start: str, end: str) -> None:
    """
    Quick-pick callback for the playback time window.

    Runs before the script re-executes, which is the only point where Streamlit
    allows a widget's session-state key to be assigned from outside the widget.
    The auto-search flag makes the new window search immediately.
    """
    st.session_state.playback_start_time = start
    st.session_state.playback_end_time = end
    st.session_state.playback_auto_search = True

def check_gpu_status() -> dict:
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        line = result.stdout.strip().split('\n')[0]
        name, used, total = [x.strip() for x in line.split(',')]
        return {"available": True, "name": name, "used_gb": float(used) / 1024.0, "total_gb": float(total) / 1024.0}
    except Exception:
        pass 
    if torch is not None and torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            return {"available": True, "name": name, "used_gb": (total_b - free_b) / (1024 ** 3), "total_gb": total_b / (1024 ** 3)}
        except Exception:
            return {"available": True, "name": torch.cuda.get_device_name(0), "used_gb": 0.0, "total_gb": 0.0}
    return {"available": False, "name": "CPU Only", "used_gb": 0.0, "total_gb": 0.0}

def check_lm_studio_status() -> tuple[bool, str]:
    try:
        resp = requests.get(settings.LM_STUDIO_HEALTH_URL, timeout=2.5)
        resp.raise_for_status()
        models = [m.get("id", "") for m in resp.json().get("data", [])]
        target = settings.LM_STUDIO_MODEL.lower()
        if any(target in m.lower() for m in models): return True, f"Online ({settings.LM_STUDIO_MODEL})"
        if models: return True, f"Online (Loaded: {', '.join(models)})"
        return False, "LM Studio server running, but no model is loaded."
    except Exception as exc:
        return False, f"Offline ({exc.__class__.__name__})"

def check_lm_studio_model(model_name: str) -> tuple[bool, str]:
    """
    Check whether one specific model id is loaded in LM Studio.

    Unlike check_lm_studio_status(), this does not treat "some other model is
    loaded" as success, so the sidebar can warn truthfully before a run.
    """
    try:
        resp = requests.get(settings.LM_STUDIO_HEALTH_URL, timeout=2.5)
        resp.raise_for_status()
        models = [m.get("id", "") for m in resp.json().get("data", [])]
    except Exception as exc:
        return False, f"LM Studio offline ({exc.__class__.__name__})"
    if not models:
        return False, "LM Studio is running but no model is loaded."
    target = str(model_name).lower()
    if any(target in m.lower() for m in models):
        return True, f"Loaded in LM Studio ({model_name})"
    return False, f"`{model_name}` is not loaded. Loaded: {', '.join(models)}"

def pick_folder_dialog(initial_dir: str = "", title: str = "Select Folder") -> str:
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        selected = filedialog.askdirectory(initialdir=initial_dir if initial_dir and os.path.isdir(initial_dir) else None, title=title)
        root.destroy()
        return str(Path(selected)) if selected else ""
    except Exception as exc:
        st.warning(f"Could not open native folder dialog: {exc}")
        return ""

def resolve_yolo_model_path(yolo_model_name: str) -> Path:
    candidates = [settings.PROJECT_ROOT / yolo_model_name, settings.MODELS_DIR / yolo_model_name, settings.PROJECT_ROOT.parent / "models" / yolo_model_name]
    existing = next((p for p in candidates if p.exists()), None)
    if existing is not None: return existing
    if settings.MODELS_DIR.exists(): return settings.MODELS_DIR / yolo_model_name
    return settings.PROJECT_ROOT / yolo_model_name

def load_selected_yolo_model(yolo_model_name: str):
    from ultralytics import YOLO
    resolved_path = resolve_yolo_model_path(yolo_model_name)
    for mod in (settings, cli, pipeline, person_detector):
        if hasattr(mod, "YOLO_MODEL_NAME"): setattr(mod, "YOLO_MODEL_NAME", yolo_model_name)
        if hasattr(mod, "MODEL_PATH"): setattr(mod, "MODEL_PATH", resolved_path)
    if st.session_state.loaded_yolo_name != yolo_model_name:
        for attr_name in ("_yolo_model", "yolo_model", "_model"):
            if hasattr(cli, attr_name): setattr(cli, attr_name, None)
        st.session_state.loaded_yolo_name = yolo_model_name
    if not resolved_path.exists():
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(resolved_path))
        if hasattr(cli, "_yolo_model"): setattr(cli, "_yolo_model", model)
        return model
    return cli._get_yolo_model()

def apply_runtime_settings(yolo_model_name, yolo_conf, delete_files, frame_cfg, frame_cfg_values,
                           known_face_thresh, face_yolo_conf, face_model_name,
                           hair_enabled, hair_tol, hair_match_thresh, hair_min_frames,
                           vlm_model_name):
    """
    Push the sidebar's live controls into every module that reads them.

    Each module imports these settings by value, so updating config.settings
    alone is not enough — every consumer keeps its own binding and has to be
    patched too. The face detector cache is cleared last, because a new
    weights file or confidence threshold must not reuse the old model.

    The VLM model is read live from ``settings.LM_STUDIO_MODEL`` by
    ``src/vlm.py``, ``src/cli.py`` and this dashboard, so a dropdown change
    takes effect on the next frame without a restart.
    """
    if isinstance(frame_cfg, dict): frame_cfg.update(frame_cfg_values)
    resolved_yolo_path = resolve_yolo_model_path(yolo_model_name)
    resolved_face_path = settings.resolve_face_model_path(face_model_name)
    updates = {
        "YOLO_MODEL_NAME": yolo_model_name, "MODEL_PATH": resolved_yolo_path, "YOLO_CONF_THRESHOLD": float(yolo_conf),
        "DELETE_FILES": bool(delete_files),
        # --- Qwen VLM ---
        "LM_STUDIO_MODEL": vlm_model_name,
        # --- Tier 1: face ---
        "KNOWN_FACE_THRESHOLD": float(known_face_thresh),
        "FACE_YOLO_MODEL_NAME": face_model_name,
        "FACE_YOLO_MODEL_PATH": resolved_face_path,
        "FACE_YOLO_CONF_THRESHOLD": float(face_yolo_conf),
        # --- Tier 2: hair fallback ---
        "HAIR_LOG_ENABLED": bool(hair_enabled),
        "HAIR_HUE_TOLERANCE": int(hair_tol), "HAIR_MATCH_THRESHOLD": float(hair_match_thresh), "HAIR_MATCH_MIN_FRAMES": int(hair_min_frames),
    }
    from src import hair
    for mod in (settings, pipeline, person_detector, cli, face, hair, vlm):
        for k, v in updates.items():
            if hasattr(mod, k): setattr(mod, k, v)
    # A changed weights file or confidence must never reuse the cached detector.
    face._FACE_DETECTOR_CACHE = None
    for var_name in ("DELETE_FILES", "_delete_mode", "delete_mode", "_delete_files"):
        if hasattr(cli, var_name): setattr(cli, var_name, bool(delete_files))

def warm_up_inference(yolo_model=None, face_detector=None, arcface_model=None):
    """
    Pay every model's first-call cost on a dummy frame.

    The first inference in a process pays CUDA context setup, cuDNN algorithm
    search and ONNX Runtime graph initialisation, which is several seconds.
    When that lands on frame 1 of the first video it poisons the KPI averages
    (a 7 000 ms "ARC Avg Speed" for 45 ms of steady-state work). Running one
    pass here, followed by analytics.stats.reset(), keeps the cold start out
    of the reported numbers.

    Args:
        yolo_model      : loaded person YOLO (optional).
        face_detector   : YOLOv8-Face model, possibly a UIFaceProxy (optional).
        arcface_model   : InsightFace FaceAnalysis app, possibly proxied
                          (optional).

    Uses a flat grey frame: the point is to execute the kernels, not to find
    anything. Best-effort — a warm-up failure must never block the batch.
    """
    dummy_bgr = np.full((640, 640, 3), 114, dtype=np.uint8)
    dummy_rgb = dummy_bgr[:, :, ::-1]

    def _unwrap(model):
        # The dashboard wraps models to mirror frames; warm-up should not draw.
        return getattr(model, "real_model", model)

    if yolo_model is not None:
        try:
            _unwrap(yolo_model)(Image.fromarray(dummy_rgb),
                                conf=settings.YOLO_CONF_THRESHOLD, verbose=False)
        except Exception as e:
            banner.cprint(f"Warm-up: person YOLO skipped ({e})", banner.C.DIM)

    if face_detector is not None:
        try:
            _unwrap(face_detector)(dummy_bgr,
                                   conf=settings.FACE_YOLO_CONF_THRESHOLD,
                                   verbose=False)
        except Exception as e:
            banner.cprint(f"Warm-up: face detector skipped ({e})", banner.C.DIM)

    if arcface_model is not None:
        try:
            arcface = _unwrap(arcface_model)
            # FaceAnalysis.get() initialises its own detector + landmark
            # models. A grey frame yields no face, so also push one chip
            # through the recognition module to warm the ArcFace session.
            arcface.get(dummy_bgr)
            modules = getattr(arcface, "models", None)
            recognition = modules.get("recognition") if isinstance(modules, dict) else None
            if recognition is not None:
                size = int(settings.FACE_EMBEDDING_SIZE)
                recognition.get_feat(np.full((size, size, 3), 114, dtype=np.uint8))
        except Exception as e:
            banner.cprint(f"Warm-up: ArcFace skipped ({e})", banner.C.DIM)

def resolve_cli_mode_arg(mode_key: str, fn) -> object:
    """Resolve a CLI-side argument for a mode key, tolerating int registries."""
    modes_dict = getattr(cli, "MODES", None)
    if isinstance(modes_dict, dict):
        try:
            src = inspect.getsource(fn)
            wants_mode = ("mode[" in src or "mode.get(" in src)
        except Exception:
            wants_mode = False
        if wants_mode:
            if mode_key in modes_dict:
                return modes_dict[mode_key]
            try:
                if int(mode_key) in modes_dict:
                    return modes_dict[int(mode_key)]
            except (TypeError, ValueError):
                pass
    return mode_key

def extract_matches_dir_from_context(context: object, mode_key: str) -> Path | None:
    if isinstance(context, Path): return context
    if isinstance(context, str) and context: return Path(context)
    if isinstance(context, dict):
        for k in ("matches_dir", "crop_dir", "crops_dir", "output_dir", "dir", "folder", "path"):
            val = context.get(k)
            if isinstance(val, (Path, str)) and val: return Path(val)
        for val in context.values():
            if isinstance(val, Path): return val
            if isinstance(val, str) and ("match" in val.lower() or "crop" in val.lower()): return Path(val)
    candidates = []
    if mode_key == "2": candidates.extend([settings.LOGS_DIR / "yolo_person_matches", settings.LOGS_DIR / "matches" / "yolo_person_matches", settings.LOGS_DIR / "person_matches"])
    elif mode_key == "1": candidates.extend([settings.LOGS_DIR / "person_matches", settings.LOGS_DIR / "matches" / "person_matches", settings.LOGS_DIR / "yolo_person_matches"])
    elif mode_key in ("3", "4"): candidates.extend([settings.LOGS_DIR / "gender_person_matches", settings.LOGS_DIR / "matches" / "gender_person_matches"])
    elif mode_key == "5": candidates.extend([settings.LOGS_DIR / "matches"])
    elif mode_key == "F": candidates.extend([settings.LOGS_DIR / "face_captures"])
    for c in candidates:
        if c.exists(): return c
    return candidates[0] if candidates else None

def clear_directory_images(folder: Path | None):
    if folder is None or not folder.exists() or not folder.is_dir(): return
    try:
        for item in folder.iterdir():
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS: item.unlink(missing_ok=True)
    except Exception: pass

def _safe_mtime(path: Path) -> float:
    try: return path.stat().st_mtime
    except OSError: return 0.0

def _safe_mtime_ns(path: Path) -> int:
    try: return path.stat().st_mtime_ns
    except OSError: return 0

@st.cache_data(show_spinner=False, ttl=10)
def _scan_images_cached(folder_str: str) -> list[str]:
    folder = Path(folder_str)
    if not folder.exists() or not folder.is_dir(): return []
    try: entries = list(folder.iterdir())
    except OSError: return []
    images: list[Path] = []
    for item in entries:
        try:
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS: images.append(item)
            elif item.is_dir():
                for sub in item.iterdir():
                    if sub.is_file() and sub.suffix.lower() in IMAGE_EXTENSIONS: images.append(sub)
        except OSError: continue
    return [str(p) for p in sorted(images, key=_safe_mtime, reverse=True)]

def collect_images_in_dir(folder: Path) -> list[Path]:
    return [Path(p) for p in _scan_images_cached(str(folder))]

def find_crops_for_run(run_data: dict, json_filename: str = "") -> list[Path]:
    candidate_dirs = []
    direct_files = []
    if json_filename and json_filename in st.session_state.run_crop_dirs:
        mapped = Path(st.session_state.run_crop_dirs[json_filename])
        if mapped.exists(): candidate_dirs.append(mapped)
    crops_info = run_data.get("crops")
    if isinstance(crops_info, dict):
        for k, val in crops_info.items():
            if isinstance(val, str) and val.strip():
                p = Path(val.strip())
                if not p.is_absolute(): p = settings.PROJECT_ROOT / p
                if p.exists():
                    if p.is_dir(): candidate_dirs.append(p)
                    elif p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS: direct_files.append(p)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, str):
                        p = Path(item)
                        if p.exists() and p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS: direct_files.append(p)
    elif isinstance(crops_info, str) and crops_info.strip():
        p = Path(crops_info.strip())
        if not p.is_absolute(): p = settings.PROJECT_ROOT / p
        if p.exists() and p.is_dir(): candidate_dirs.append(p)
    elif isinstance(crops_info, list):
        for item in crops_info:
            if isinstance(item, str):
                p = Path(item)
                if p.exists() and p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS: direct_files.append(p)
    fh_info = run_data.get("face_and_hair")
    if isinstance(fh_info, dict) and "matches_dir" in fh_info:
        v = fh_info.get("matches_dir")
        if isinstance(v, str) and v.strip():
            p = Path(v.strip())
            if not p.is_absolute(): p = settings.PROJECT_ROOT / p
            if p.exists() and p.is_dir(): candidate_dirs.append(p)
    if direct_files: return direct_files
    mode_str = str(run_data.get("mode", "")).lower()
    if mode_str == "f" or "capture" in mode_str: candidate_dirs.extend([settings.LOGS_DIR / "face_captures"])
    elif "5" in mode_str or "known" in mode_str or "target" in mode_str: candidate_dirs.extend([settings.LOGS_DIR / "matches"])
    elif "2" in mode_str or "yolo" in mode_str: candidate_dirs.extend([settings.LOGS_DIR / "yolo_person_matches", settings.LOGS_DIR / "matches" / "yolo_person_matches", settings.LOGS_DIR / "person_matches"])
    elif "1" in mode_str or "person" in mode_str: candidate_dirs.extend([settings.LOGS_DIR / "person_matches", settings.LOGS_DIR / "yolo_person_matches", settings.LOGS_DIR / "matches" / "person_matches"])
    elif "3" in mode_str or "4" in mode_str or "female" in mode_str or "male" in mode_str or "gender" in mode_str: candidate_dirs.extend([settings.LOGS_DIR / "gender_person_matches", settings.LOGS_DIR / "matches" / "gender_person_matches"])
    if settings.LOGS_DIR.exists():
        for d in sorted([p for p in settings.LOGS_DIR.iterdir() if p.is_dir() and p.name not in ("run_logs", "last_folder")], key=lambda p: p.stat().st_mtime, reverse=True):
            if d not in candidate_dirs: candidate_dirs.append(d)
    for folder in candidate_dirs:
        imgs = collect_images_in_dir(folder)
        if imgs: return imgs
    return []

def extract_box_and_conf(det) -> tuple[list | np.ndarray | None, float | None]:
    box, conf = None, None
    if isinstance(det, dict):
        for key in ("box", "bbox", "xyxy"):
            if key in det and det[key] is not None: box = det[key]; break
        for key in ("conf", "confidence"):
            if key in det and det[key] is not None: conf = det[key]; break
    elif isinstance(det, np.ndarray):
        arr = np.asarray(det).ravel()
        if arr.size == 4 and arr.dtype.kind in "fiub": box = arr
        elif arr.size == 5 and arr.dtype.kind in "fiub": box, conf = arr[:4], float(arr[4])
    elif isinstance(det, (tuple, list)) and len(det) >= 2:
        if hasattr(det[0], "__len__") and len(det[0]) == 4: box, conf = det[0], det[1]
        elif hasattr(det[1], "__len__") and len(det[1]) == 4: conf, box = det[0], det[1]
        elif len(det) == 4 and all(isinstance(x, (int, float, np.number)) for x in det): box = det
    return box, conf

def draw_yolo_boxes(pil_img: Image.Image, detections: list) -> Image.Image:
    annotated = pil_img.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    for det in detections or []:
        box, conf = extract_box_and_conf(det)
        if box is not None and len(box) == 4:
            x1, y1, x2, y2 = [int(v) for v in box]
            draw.rectangle([x1, y1, x2, y2], outline="#22c55e", width=3)
            label = f"Person {conf:.2f}" if isinstance(conf, (float, int, np.floating)) else "Person"
            draw.rectangle([x1, max(0, y1 - 18), x1 + 95, y1], fill="#22c55e")
            draw.text((x1 + 4, max(0, y1 - 16)), label, fill="#000000")
    return annotated

@st.cache_data(show_spinner=False, ttl=10)
def list_run_jsons() -> list[Path]:
    if not settings.RUN_LOGS_DIR.exists(): return []
    return sorted(settings.RUN_LOGS_DIR.glob("run_*.json"), key=_safe_mtime, reverse=True)

@st.cache_data(show_spinner=False, ttl=30)
def load_json_file_cached(path_str: str, mtime_ns: int) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))

@st.cache_data(show_spinner=False, ttl=30)
def read_text_file_cached(path_str: str, mtime_ns: int) -> str:
    return Path(path_str).read_text(encoding="utf-8")

@st.cache_data(show_spinner=False, ttl=2)
def read_log_tail_cached(path_str: str, size: int, mtime_ns: int, max_lines: int = 50) -> str:
    path = Path(path_str)
    try:
        with path.open("rb") as f:
            if size > 65536: f.seek(size - 65536)
            data = f.read().decode("utf-8", errors="replace")
    except OSError: return ""
    lines = data.splitlines()[-max_lines:]
    return "\n".join(ANSI_ESCAPE_RE.sub("", line) for line in lines)

@st.cache_resource(show_spinner=False)
def load_face_models_cached(weights_path: str):
    """
    Load YOLOv8-Face + ArcFace once per process.

    Keyed on the absolute weights path so switching the dropdown loads a new
    detector rather than silently reusing the previously cached one.
    """
    detector = face.load_face_detector(weights_path)
    arcface = face.load_arcface_model()
    return detector, arcface

@st.cache_data(show_spinner=False, ttl=5)
def scan_alerts_cached(alerts_dir_str: str) -> list[str]:
    alerts_dir = Path(alerts_dir_str)
    if not alerts_dir.exists(): return []
    try: files = list(alerts_dir.glob("*.jpg"))
    except OSError: return []
    return [str(p) for p in sorted(files, key=_safe_mtime, reverse=True)]

@st.cache_data(show_spinner=False, ttl=5)
def scan_live_frames_cached(live_dir_str: str) -> list[str]:
    live_dir = Path(live_dir_str)
    if not live_dir.exists(): return []
    try: files = list(live_dir.glob("frame_*.jpg"))
    except OSError: return []
    return [str(p) for p in sorted(files, key=_safe_mtime, reverse=True)]

def clear_dashboard_caches():
    for cached_fn in (_scan_images_cached, list_run_jsons, load_json_file_cached, read_text_file_cached, read_log_tail_cached, scan_alerts_cached, scan_live_frames_cached):
        try: cached_fn.clear()
        except Exception: pass


@st.fragment(run_every="2s", key="alerts_live_monitor")
def render_alerts_monitor(bg_log_path: Path) -> None:
    """
    Live console and frame gallery for the background AI service.

    This is a fragment so only this block reruns every two seconds. The old
    st_autorefresh call reran the entire app on every tick, which also re-ran
    the sidebar's LM Studio checks and made the dashboard look permanently
    busy. Keeping the refresh scoped here leaves the rest of the page - and
    its widgets - untouched while the service is running.
    """
    bg_process = st.session_state.get("bg_process")
    is_running = bg_process is not None and bg_process.poll() is None
    if is_running:
        st.markdown("<div class='safe-badge'>BACKGROUND AI: RUNNING</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='delete-warning'>BACKGROUND AI: STOPPED</div>", unsafe_allow_html=True)

    st.divider()
    col_console, col_gallery = st.columns([1, 1])

    with col_console:
        st.markdown("#### LIVE AI CONSOLE")
        if bg_log_path.exists():
            try:
                bg_stat = bg_log_path.stat()
                log_text = read_log_tail_cached(str(bg_log_path), bg_stat.st_size, bg_stat.st_mtime_ns, 50)
                st.code(log_text if log_text else "Waiting for output...", language="text")
            except OSError: st.info("Console log is not readable yet.")
        else: st.info("Console will appear here once you start the AI.")

    with col_gallery:
        view_mode = st.radio("View Mode", ["LATEST ALERTS", "LIVE FRAME INSPECTION"], horizontal=True)

        if view_mode == "LIVE FRAME INSPECTION":
            st.markdown("#### LIVE AI VIEW")
            st.caption("Shows the most recent frames processed by the background workers.")
            live_frames_dir = settings.LOGS_DIR / "alerts" / "live"

            if live_frames_dir.exists():
                frames = [Path(p) for p in scan_live_frames_cached(str(live_frames_dir))]
                if not frames: st.info("Waiting for the next motion event to generate a frame...")
                else:
                    latest_frames = frames[:4]
                    row1_cols = st.columns(2); row2_cols = st.columns(2)
                    for idx, frame_path in enumerate(latest_frames):
                        target_col = row1_cols[idx] if idx < 2 else row2_cols[idx - 2]
                        with target_col:
                            img_bytes = safe_image(frame_path)
                            if img_bytes:
                                try:
                                    ts = float(frame_path.stem.split("_")[1])
                                    time_str = datetime.fromtimestamp(ts).strftime("%H:%M:%S")
                                except Exception: time_str = "Unknown"
                                st.image(img_bytes, caption=f"Worker Frame - {time_str}", width="stretch")
                    st.caption(f"Active Threads: showing latest {len(latest_frames)} frames")
            else: st.info("Waiting for the background AI to start...")

        else:
            st.markdown("#### LATEST ALERTS")

            # Alert Filter
            alert_filter = st.selectbox("Alert Filter", ["Show All Alerts", "Known Only", "Unknown Only"])

            alerts_dir = settings.LOGS_DIR / "alerts"
            alert_files = [Path(p) for p in scan_alerts_cached(str(alerts_dir))]

            # Apply filter
            if alert_filter == "Known Only":
                alert_files = [p for p in alert_files if "KNOWN_" in p.name]
            elif alert_filter == "Unknown Only":
                alert_files = [p for p in alert_files if "UNKNOWN_" in p.name or "HAIR_MATCH_" in p.name]

            if not alert_files:
                st.info(f"No alerts saved yet (Filter: {alert_filter}).")
            else:
                st.metric("Total Alerts (Filtered)", len(alert_files))
                items_per_page = 10
                total_pages = (len(alert_files) + items_per_page - 1) // items_per_page
                page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1) if total_pages > 1 else 1
                start_idx = (page - 1) * items_per_page
                end_idx = start_idx + items_per_page
                display_files = alert_files[start_idx:end_idx]
                st.caption(f"Showing {start_idx + 1}–{min(end_idx, len(alert_files))} of {len(alert_files)} alerts")

                grid_cols = st.columns(2)
                for idx, filepath in enumerate(display_files):
                    with grid_cols[idx % 2]:
                        img_bytes = safe_image(filepath)
                        if img_bytes:
                            st.image(img_bytes, caption=filepath.name, width="stretch")

# =============================================================================
# PAGE SETUP & CUSTOM STYLING
# =============================================================================

st.set_page_config(
    page_title="NVR Vision AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    /* =========================================================================
       NVR VISION AI - INTELLIGENCE PLATFORM
       Base palette, fonts and radii come from .streamlit/config.toml.
       This sheet only covers what the theme config cannot express:
       the header card, tab navigation, outlined buttons and mono readouts.
       ========================================================================= */

    html, body, [data-testid="stAppViewContainer"] { font-family: 'Inter', sans-serif; }

    /* Hard edges everywhere - no rounded corners, no drop shadows. */
    *, *::before, *::after { border-radius: 0px !important; box-shadow: none !important; }

    [data-testid="stAppViewContainer"] { background-color: #101418; }
    [data-testid="stHeader"] { background-color: #101418; border-bottom: 1px solid #1E252D; }
    /* The app toolbar is NOT hidden: it hosts the sidebar expand button.
       Only the Deploy button, the actions slot and the main menu go away. */
    [data-testid="stToolbar"] { display: flex !important; }
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbarActions"],
    [data-testid="stMainMenu"],
    [data-testid="stDecoration"], #MainMenu, footer { display: none !important; }

    [data-testid="stSidebar"] { background-color: #141A20; border-right: 1px solid #2B343E; }
    [data-testid="stSidebar"] hr { border-color: #2B343E; }

    /* ---- Sidebar toggles: always reachable when the panel is collapsed ----
       Streamlit moves the toggle between the sidebar header
       (stSidebarCollapseButton) and the app header (stExpandSidebarButton)
       depending on state, so both are covered, plus the legacy
       stSidebarCollapsedControl testid used by older releases. */
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stExpandSidebarButton"] {
        z-index: 9999 !important;
        visibility: visible !important;
        opacity: 1 !important;
        color: #548FC7 !important;
    }
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stExpandSidebarButton"] { display: inline-flex !important; }
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"] {
        display: flex !important;
        background-color: #101418;
        border: 1px solid #2B343E;
    }
    [data-testid="stSidebarCollapseButton"]:hover,
    [data-testid="stExpandSidebarButton"]:hover {
        background-color: #191F26;
        border-color: #548FC7;
    }
    [data-testid="stSidebarCollapsedControl"] [data-testid="stIconMaterial"],
    [data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
    [data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"],
    [data-testid="stSidebarCollapsedControl"] svg,
    [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="stExpandSidebarButton"] svg {
        color: #548FC7 !important;
        fill: #548FC7 !important;
        background-color: transparent !important;
    }

    /* ---- Header card ---- */
    .umbrella-header {
        background: #191F26;
        border: 1px solid #2B343E;
        border-left: 2px solid #548FC7;
        padding: 0.85rem 1.15rem;
        margin-bottom: 1.1rem;
    }
    .umbrella-title {
        color: #E4EAF0;
        font-size: 1.25rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        margin: 0;
        line-height: 1.2;
    }
    .umbrella-subtitle {
        color: #8995A2;
        font-size: 0.62rem;
        font-weight: 500;
        letter-spacing: 0.32em;
        text-transform: uppercase;
        margin-top: 0.35rem;
    }

    /* ---- Status banners ---- */
    .delete-warning {
        background: rgba(212, 92, 98, 0.10);
        border: 1px solid #D45C62;
        color: #D45C62;
        padding: 0.55rem 0.8rem;
        font-size: 0.70rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
    }
    .safe-badge {
        background: rgba(54, 164, 119, 0.10);
        border: 1px solid #36A477;
        color: #36A477;
        padding: 0.55rem 0.8rem;
        font-size: 0.70rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
    }

    /* ---- Headings ---- */
    h1, h2, h3, h4, h5 {
        font-family: 'Inter', sans-serif;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        font-weight: 600;
    }
    h3 { border-bottom: 1px solid #2B343E; padding-bottom: 0.35rem; }

    /* ---- Tab navigation ---- */
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        background: transparent;
        gap: 1.05rem;
        border-bottom: 1px solid #2B343E;
    }
    [data-testid="stTabs"] button[data-baseweb="tab"] {
        background: transparent;
        padding: 0.45rem 0;
        color: #8995A2;
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        white-space: nowrap;
    }
    [data-testid="stTabs"] button[data-baseweb="tab"]:hover {
        background: transparent;
        color: #E4EAF0;
    }
    [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        color: #548FC7;
        text-shadow: 0 0 10px rgba(84, 143, 199, 0.55);
    }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"],
    [data-testid="stTabs"] [data-baseweb="tab-border"] {
        background-color: #548FC7;
        height: 1px;
    }

    /* ---- Buttons: outlined, technical ---- */
    .stButton > button,
    .stDownloadButton > button,
    .stFormSubmitButton > button {
        background: transparent;
        border: 1px solid #548FC7;
        color: #548FC7;
        font-family: 'Inter', sans-serif;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.45rem 0.9rem;
        transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: rgba(84, 143, 199, 0.10);
        border-color: #7FB2DD;
        color: #7FB2DD;
    }
    .stButton > button:focus:not(:active),
    .stDownloadButton > button:focus:not(:active) {
        border-color: #548FC7;
        color: #7FB2DD;
        outline: none;
    }
    .stButton > button:disabled,
    .stDownloadButton > button:disabled {
        background: transparent;
        border-color: #2B343E;
        color: #4C5661;
    }

    /* ---- Metrics ---- */
    [data-testid="stMetricValue"] {
        color: #E4EAF0;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        font-size: 1.15rem !important;
        letter-spacing: -0.01em;
        text-shadow: 0 0 12px rgba(228, 234, 240, 0.18);
    }
    [data-testid="stMetricValue"] > div {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere !important;
        line-height: 1.25 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #8995A2;
        font-size: 0.58rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] div {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        line-height: 1.35 !important;
    }
    [data-testid="stMetricDelta"] { font-family: 'JetBrains Mono', monospace; }

    /* ---- Captions / secondary text ---- */
    [data-testid="stCaptionContainer"] p {
        color: #8995A2;
        font-size: 0.72rem;
        letter-spacing: 0.02em;
    }

    /* ---- Console / code blocks ---- */
    [data-testid="stCode"] pre,
    .stCode pre,
    pre {
        background-color: #050505 !important;
        border: 1px solid #2B343E;
        color: #36A477 !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
    }
    [data-testid="stCode"] code { color: #36A477 !important; }
    code { font-family: 'JetBrains Mono', monospace; color: #7FB2DD; }

    /* ---- Expanders: control-panel sections ---- */
    [data-testid="stExpander"] details {
        background: #191F26;
        border: 1px solid #2B343E;
    }
    [data-testid="stExpander"] summary {
        background: #1E252D;
        color: #8995A2;
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        padding: 0.45rem 0.7rem;
    }
    [data-testid="stExpander"] summary:hover { color: #E4EAF0; }

    /* ---- Inputs ---- */
    [data-baseweb="input"],
    [data-baseweb="select"] > div,
    [data-baseweb="textarea"],
    [data-baseweb="base-input"] {
        background-color: #141A20 !important;
        border-color: #2B343E !important;
    }
    [data-baseweb="input"]:focus-within,
    [data-baseweb="select"] > div:focus-within {
        border-color: #548FC7 !important;
    }

    /* ---- Tables ---- */
    [data-testid="stDataFrame"] { border: 1px solid #2B343E; }

    /* ---- Section label used inside tab bodies ---- */
    .section-label {
        color: #8995A2;
        font-size: 0.62rem;
        font-weight: 600;
        letter-spacing: 0.28em;
        text-transform: uppercase;
        border-bottom: 1px solid #2B343E;
        padding-bottom: 0.35rem;
        margin: 0.2rem 0 0.8rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# =============================================================================
# SESSION STATE
# =============================================================================
# The delete toggle must start from the value the process booted with, not
# from settings.DELETE_FILES: apply_runtime_settings() rewrites that attribute
# on every rerun, so re-reading it would leak one browser session's LIVE DELETE
# choice into the next session.
_STARTUP_DELETE_FILES = bool(settings.DELETE_FILES)

if "log_lines" not in st.session_state: st.session_state.log_lines = []
if "folder_path" not in st.session_state: st.session_state.folder_path = str(cli._load_last_folder() or "")
if "selected_run_json_name" not in st.session_state: st.session_state.selected_run_json_name = None
if "run_crop_dirs" not in st.session_state: st.session_state.run_crop_dirs = {}
if "loaded_yolo_name" not in st.session_state: st.session_state.loaded_yolo_name = settings.YOLO_MODEL_NAME
if "playback_clips" not in st.session_state: st.session_state.playback_clips = []
if "playback_has_searched" not in st.session_state: st.session_state.playback_has_searched = False
if "playback_clip_idx" not in st.session_state: st.session_state.playback_clip_idx = 0
if "playback_mp4_path" not in st.session_state: st.session_state.playback_mp4_path = None
if "playback_result" not in st.session_state: st.session_state.playback_result = None
if "playback_time_range" not in st.session_state: st.session_state.playback_time_range = None
if "playback_start_time" not in st.session_state: st.session_state.playback_start_time = "00:00"
if "playback_end_time" not in st.session_state: st.session_state.playback_end_time = "23:59"
# LM Studio status is cached on purpose. The alerts tab refreshes every two
# seconds, and an HTTP check on every rerun queued behind Qwen inference and
# made the whole dashboard spend its time waiting on LM Studio.
if "lm_status_cache" not in st.session_state: st.session_state.lm_status_cache = None
if "vlm_status_cache" not in st.session_state:
    st.session_state.vlm_status_cache = {"model": None, "ok": None, "msg": "Not checked yet."}
if "delete_files_toggle" not in st.session_state:
    st.session_state.delete_files_toggle = _STARTUP_DELETE_FILES

# =============================================================================
# LIVE RTSP PROCESSOR
# =============================================================================
class RTSPYoloProcessor(VideoProcessorBase):
    """
    Live NVR frame processor: person detection plus optional known-face overlay.

    Face matching is expensive and can fail (missing weights, empty database,
    ArcFace unavailable). It therefore runs on a subset of frames and every
    call is wrapped: on the first failure the overlay disables itself and the
    stream keeps running with plain person boxes.
    """

    FACE_MATCH_EVERY_N_FRAMES = 5

    # BGR renderings of the platform palette.
    _COLOR_OK = (119, 164, 54)       # #36A477 success
    _COLOR_UNKNOWN = (98, 92, 212)   # #D45C62 danger
    _COLOR_ACCENT = (199, 143, 84)   # #548FC7 accent

    def __init__(self, rtsp_url, model, face_db=None, face_overlay=False,
                 face_detector=None, arcface_model=None):
        self.model = model
        self.face_db = face_db
        self.face_detector = face_detector
        self.arcface_model = arcface_model
        self.face_overlay = bool(face_overlay)
        self.face_enabled = bool(face_overlay and face_db and face_db.get("people"))
        self.face_error = None
        self._frame_index = 0
        self._last_labels = {}
        self.cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.latest_frame = None
        self.running = True
        self.status = "Connecting to NVR..."
        if self.face_overlay and not self.face_enabled:
            print("[live] Face overlay requested but no known faces are loaded; "
                  "falling back to person detection only.")
        self.thread = threading.Thread(target=self._update_frame, daemon=True)
        self.thread.start()

    def _update_frame(self):
        try:
            if not self.cap.isOpened():
                self.status = "Failed to open RTSP stream."
                return
            self.status = "Live"
            while self.running:
                ret, frame = self.cap.read()
                if ret: self.latest_frame = frame
                else: self.status = "Stream disconnected."; time.sleep(0.1)
        except Exception as e: self.status = f"Error: {e}"

    def _match_person(self, person_crop):
        """Run the known-face matcher. Never raises - failure disables the overlay."""
        try:
            return face.match_known_face(
                person_crop, self.face_db, self.face_detector, self.arcface_model,
                settings.KNOWN_FACE_THRESHOLD,
            )
        except Exception as exc:
            if self.face_error is None:
                print(f"[live] Face recognition disabled: {exc}")
            self.face_error = str(exc)
            self.face_enabled = False
            return ("Unknown", 0.0, 0)

    def recv(self, frame):
        if self.latest_frame is None:
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(img, self.status, (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        img = self.latest_frame.copy()
        results = self.model(img, conf=settings.YOLO_CONF_THRESHOLD, verbose=False)[0]

        self._frame_index += 1
        run_face_now = bool(
            self.face_enabled and self._frame_index % self.FACE_MATCH_EVERY_N_FRAMES == 1
        )

        for idx, box in enumerate(results.boxes):
            if int(box.cls[0]) != 0:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
            label = None

            if self.face_enabled:
                if run_face_now:
                    person_crop = img[y1:y2, x1:x2]
                    if person_crop.size > 0:
                        label = self._match_person(person_crop)
                        self._last_labels[idx] = label
                if label is None:
                    label = self._last_labels.get(idx)

                if label is not None:
                    name, score, _size = label
                    if name != "Unknown":
                        cv2.rectangle(img, (x1, y1), (x2, y2), self._COLOR_OK, 2)
                        cv2.putText(img, f"{name} {score:.2f}", (x1, max(18, y1 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, self._COLOR_OK, 2)
                    else:
                        cv2.rectangle(img, (x1, y1), (x2, y2), self._COLOR_UNKNOWN, 2)
                        cv2.putText(img, "UNKNOWN", (x1, max(18, y1 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, self._COLOR_UNKNOWN, 2)
                    continue

            cv2.rectangle(img, (x1, y1), (x2, y2), self._COLOR_ACCENT, 2)
            cv2.putText(img, f"Person {float(box.conf[0]):.2f}", (x1, max(18, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self._COLOR_ACCENT, 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


# =============================================================================
# HEADER BANNER
# =============================================================================
logo_path = _PROJECT_ROOT / "assets" / "logo.png"
logo_b64 = get_base64_image(logo_path)
logo_html = f'<img src="data:image/png;base64,{logo_b64}" width="65" style="margin-right: 20px; border-radius: 8px;">' if logo_b64 else ""

st.markdown(f"""
    <div class="umbrella-header" style="display: flex; align-items: center; justify-content: space-between;">
        <div style="display: flex; align-items: center;">
            {logo_html}
            <div>
                <div class="umbrella-title">NVR VISION AI</div>
                <div class="umbrella-subtitle">SURVEILLANCE INTELLIGENCE PLATFORM</div>
            </div>
        </div>
        <div style="text-align: right; font-family: 'JetBrains Mono', monospace;">
            <div style="color: #548FC7; font-size: 0.60rem; letter-spacing: 0.20em; text-transform: uppercase;">SECURE SESSION</div>
            <div style="color: #8995A2; font-size: 0.62rem; letter-spacing: 0.06em;">{datetime.now().strftime('%Y-%m-%d  %H:%M')}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    # Only touched inside the Qwen branch of SYSTEM OVERVIEW, but always needed
    # by apply_runtime_settings() further down.
    vlm_model_choice = settings.LM_STUDIO_MODEL
    selected_mode_key = st.selectbox("Operation Mode", options=list(MODE_DEFINITIONS.keys()), format_func=mode_label, index=4)
    active_mode_meta = MODE_DEFINITIONS[selected_mode_key]
    st.caption(active_mode_meta.get("description", ""))

    # -------------------------------------------------------------------------
    # SECTION 1: SYSTEM OVERVIEW
    # -------------------------------------------------------------------------
    with st.expander("SYSTEM OVERVIEW", expanded=False):
        if st.button("REFRESH SYSTEM STATUS", width="stretch"):
            # Explicit user action: safe to talk to LM Studio once. The
            # automatic reruns below never perform network calls.
            clear_dashboard_caches()
            st.session_state.lm_status_cache = check_lm_studio_status()
            st.rerun()
        gpu_info = check_gpu_status()
        if gpu_info["available"]: st.success(f"**GPU Active:** {gpu_info['name']}\n\nVRAM Used: `{gpu_info['used_gb']:.2f} / {gpu_info['total_gb']:.1f} GB`")
        else: st.warning("**GPU:** Not detected (Running on CPU)")

        if active_mode_meta["needs_qwen"]:
            lm_cached = st.session_state.lm_status_cache
            if lm_cached is None:
                st.caption("**LM Studio:** not checked. Use REFRESH SYSTEM STATUS or Check LM Studio Now.")
            elif lm_cached[0]: st.success(f"**LM Studio:** {lm_cached[1]}")
            else: st.error(f"**LM Studio:** {lm_cached[1]}")

        st.markdown("**🧠 VLM Model**")
        vlm_choices = list(settings.VLM_MODEL_CHOICES)
        current_vlm = settings.LM_STUDIO_MODEL
        if current_vlm not in vlm_choices:
            vlm_choices = [current_vlm] + vlm_choices
        vlm_model_choice = st.selectbox(
            "LM Studio Model",
            options=vlm_choices,
            index=vlm_choices.index(current_vlm),
            key="vlm_model_select",
            help="The model must be loaded in LM Studio's Local Server before you switch.",
        )

        # Changing the dropdown invalidates the cached result, but does not
        # trigger a check: only the button below contacts LM Studio.
        vlm_status = st.session_state.vlm_status_cache
        if vlm_status.get("model") != vlm_model_choice:
            vlm_status = {"model": vlm_model_choice, "ok": None, "msg": "Not checked yet."}
            st.session_state.vlm_status_cache = vlm_status

        if vlm_status["ok"] is True:
            st.success(f"✅ {vlm_status['msg']}")
        elif vlm_status["ok"] is False:
            st.warning(f"Selected model `{vlm_model_choice}` is not yet loaded in LM Studio.")
            st.caption(vlm_status["msg"])
        else:
            st.caption("LM Studio status not checked yet.")

        if st.button("🔄 Check LM Studio Now", key="check_vlm_now", width="stretch"):
            vlm_ok, vlm_msg = check_lm_studio_model(vlm_model_choice)
            st.session_state.vlm_status_cache = {
                "model": vlm_model_choice, "ok": vlm_ok, "msg": vlm_msg,
            }
            # Keep the general health badge in sync with the same check.
            st.session_state.lm_status_cache = (vlm_ok, vlm_msg)
            st.rerun()

    # -------------------------------------------------------------------------
    # SECTION 2: KNOWN FACES DATABASE
    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    # Face weights selection lives in YOLO CONFIGURATION (section 4) so both
    # detector dropdowns sit next to each other. It is resolved here, before
    # the DB section, because REBUILD FACE DATABASE must know which weights it
    # is about to use. On the rerun triggered by a change, session_state
    # already carries the new selection, so the rebuild always sees it.
    face_yolo_options = list(settings.FACE_YOLO_MODELS)
    face_model_choice = st.session_state.get("face_model_select", settings.FACE_YOLO_MODEL_NAME)
    if face_model_choice not in face_yolo_options: face_yolo_options.append(face_model_choice)
    face_weights_path = settings.resolve_face_model_path(face_model_choice)

    with st.expander("KNOWN FACES DATABASE", expanded=False):
        st.caption(f"Active weights: `{face_model_choice}` - change it under YOLO CONFIGURATION.")

        # Graceful degradation: the dropdown is always usable, but a model that
        # is not on disk blocks the rebuild instead of raising a raw traceback.
        if face_weights_path is None:
            st.error(f"Weights `{face_model_choice}` not found. Place the file in the project `models/` directory.")
        else:
            st.caption(f"Weights found: `{face_weights_path.name}`")

        if st.button("REBUILD FACE DATABASE", width="stretch", disabled=face_weights_path is None):
            try:
                targets_dir = settings.PROJECT_ROOT / "targets"
                with st.spinner("Scanning targets/ and generating embeddings..."):
                    rebuilt_db = build_face_database(targets_dir, settings.FACE_DB_PATH)
                rebuilt_people = list(rebuilt_db.get("people", {}).keys())
                rebuilt_skipped = list(rebuilt_db.get("skipped", []))
                if rebuilt_people:
                    msg = f"Database rebuilt: **{len(rebuilt_people)}** person(s) - {', '.join(rebuilt_people)}."
                else:
                    msg = "Rebuild finished, but no usable faces were found. Check `targets/<person_name>/` photos."
                if rebuilt_skipped: msg += f" Skipped: {', '.join(rebuilt_skipped)}."
                st.success(msg)
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Failed to build DB: {e}")

        if settings.FACE_DB_PATH.exists():
            try:
                db = load_face_database(settings.FACE_DB_PATH)
                people = db.get("people", {})
                if people: st.caption(f"DB ACTIVE - **{len(people)}** known face(s) loaded.")
                else: st.caption("DB file exists but contains no people. Add photos and rebuild.")
            except Exception as e: st.error(f"Could not read face database: {e}")
        else:
            st.caption("No database yet. Add photos to `targets/<person_name>/` and rebuild.")

    # -------------------------------------------------------------------------
    # SECTION 3: SAFETY & FILE MANAGEMENT
    # -------------------------------------------------------------------------
    with st.expander("SAFETY & FILE MANAGEMENT", expanded=False):
        delete_files_toggle = st.toggle("Delete Flagged Videos (DELETE_FILES)", key="delete_files_toggle")
        clear_gallery_on_run = st.toggle("Clear Previous Snapshots on New Run", value=True)
        if delete_files_toggle and selected_mode_key not in ("5", "F"): st.markdown('<div class="delete-warning">LIVE DELETE ACTIVE: Videos without the target will be permanently deleted!</div>', unsafe_allow_html=True)
        else: st.markdown('<div class="safe-badge">SAFE MODE (DRY-RUN): No video files will be deleted.</div>', unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # SECTION 4: YOLO CONFIGURATION
    # -------------------------------------------------------------------------
    with st.expander("YOLO CONFIGURATION", expanded=False):
        yolo_options = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"]
        current_yolo_idx = yolo_options.index(settings.YOLO_MODEL_NAME) if settings.YOLO_MODEL_NAME in yolo_options else 0
        yolo_model_choice = st.selectbox("Person YOLO Weights", options=yolo_options, index=current_yolo_idx)

        # Face detector weights mirror the person detector controls. Changing
        # this invalidates every stored embedding, hence the rebuild reminder.
        current_face_idx = face_yolo_options.index(settings.FACE_YOLO_MODEL_NAME) if settings.FACE_YOLO_MODEL_NAME in face_yolo_options else 0
        face_yolo_choice = st.selectbox(
            "Face YOLO Weights File", options=face_yolo_options, index=current_face_idx,
            key="face_model_select",
        )
        st.caption("⚠️ Changing the face model requires rebuilding the database.")
        if face_yolo_choice != face_model_choice:
            st.warning(f"Rebuild pending: the database still holds embeddings from `{face_model_choice}`.")

        yolo_conf_slider = st.slider("YOLO Confidence Threshold", 0.15, 0.90, float(settings.YOLO_CONF_THRESHOLD), 0.05)

    # -------------------------------------------------------------------------
    # SECTION 5: FRAME SAMPLING & RESOLUTION
    # -------------------------------------------------------------------------
    with st.expander("FRAME SAMPLING & RESOLUTION", expanded=False):
        st.caption(f"Active config: {active_mode_meta['name']}")
        active_frame_cfg = active_mode_meta["frame_config"]
        cfg_interval = st.number_input("Interval Between Frames (sec)", 1, 30, int(active_frame_cfg["interval_seconds"]))
        col_min, col_max = st.columns(2)
        with col_min: cfg_min_frames = st.number_input("Min Frames", 1, 50, int(active_frame_cfg["min_frames"]))
        with col_max: cfg_max_frames = st.number_input("Max Frames", 2, 120, int(active_frame_cfg["max_frames"]))

        st.caption("Snapshot & Frame Resolution")
        res_mode = st.radio("Resolution Control Mode", ["Preset Widths", "Custom Pixel Slider"], horizontal=True, label_visibility="collapsed")
        curr_width = int(active_frame_cfg["width"])
        if res_mode == "Preset Widths":
            preset_map = {384: "384 px", 512: "512 px", 768: "768 px", 1024: "1024 px", 1280: "1280 px", 1920: "1920 px", 2560: "2560 px"}
            if curr_width not in preset_map: preset_map[curr_width] = f"{curr_width} px"
            sorted_widths = sorted(preset_map.keys())
            cfg_width = st.selectbox("Sampled Frame Width (px)", sorted_widths, sorted_widths.index(curr_width), format_func=lambda w: preset_map[w])
        else: cfg_width = st.slider("Custom Sampled Frame Width (px)", 320, 2560, min(max(curr_width, 320), 2560), 64)

        snapshot_jpeg_quality = st.slider("Saved Snapshot Crop Quality (%)", 50, 100, 95, 5)

    # -------------------------------------------------------------------------
    # SECTION 6: FACE RECOGNITION CONFIGURATION
    # -------------------------------------------------------------------------
    # Defaults are read before the expander so apply_runtime_settings() always
    # receives a complete argument set, even if the controls below are hidden.
    known_face_thresh_val = float(settings.KNOWN_FACE_THRESHOLD)
    face_yolo_conf_val = float(settings.FACE_YOLO_CONF_THRESHOLD)
    hair_enabled_val = bool(settings.HAIR_LOG_ENABLED)
    hair_tol_val = int(settings.HAIR_HUE_TOLERANCE)
    hair_match_thresh_val = float(settings.HAIR_MATCH_THRESHOLD)
    hair_min_frames_val = int(settings.HAIR_MATCH_MIN_FRAMES)

    with st.expander("FACE RECOGNITION CONFIGURATION", expanded=False):
        if selected_mode_key not in ("5", "F"):
            st.caption("These values apply to Mode 5 (face recognition) and Mode F (face capture).")
        known_face_thresh_val = st.slider(
            "Known-Face Match Threshold", 0.15, 0.80, float(settings.KNOWN_FACE_THRESHOLD), 0.01,
            help="Cosine similarity required to accept a known face. Lower matches more faces but raises false positives.",
        )
        face_yolo_conf_val = st.slider(
            "YOLOv8-Face Confidence", 0.10, 0.90, float(settings.FACE_YOLO_CONF_THRESHOLD), 0.05,
            help="Detection confidence for the face detector, independent of the person detector above.",
        )
        hair_enabled_val = st.checkbox("Enable Hair Logging", value=bool(settings.HAIR_LOG_ENABLED))
        if hair_enabled_val:
            hair_tol_val = st.slider("Hair Hue Tolerance (deg)", 5, 60, int(settings.HAIR_HUE_TOLERANCE))
            hair_match_thresh_val = st.slider("Hair Match Threshold", 0.50, 1.50, float(settings.HAIR_MATCH_THRESHOLD), 0.01,
                                              help="Values above 1.0 disable hair flagging entirely.")
            hair_min_frames_val = st.number_input("Hair Min Matching Frames", 1, 10, int(settings.HAIR_MATCH_MIN_FRAMES))

    apply_runtime_settings(
        yolo_model_choice, yolo_conf_slider, delete_files_toggle, active_mode_meta["frame_config"],
        {"interval_seconds": int(cfg_interval), "min_frames": int(cfg_min_frames), "max_frames": int(cfg_max_frames), "width": int(cfg_width)},
        known_face_thresh_val, face_yolo_conf_val, face_yolo_choice,
        hair_enabled_val, hair_tol_val, hair_match_thresh_val, hair_min_frames_val,
        vlm_model_choice,
    )

# =============================================================================
# MAIN TABS
# =============================================================================
tab_run, tab_live, tab_alerts, tab_playback, tab_inspector, tab_results, tab_history = st.tabs(
    ["RUN BATCH", "LIVE NVR", "AI ALERTS", "PLAYBACK", "INSPECTOR", "GALLERY", "HISTORY"]
)

# -----------------------------------------------------------------------------
# TAB 1: RUN PIPELINE
# -----------------------------------------------------------------------------
with tab_run:
    st.subheader(f"Active Mode: {mode_label(selected_mode_key)}")
    col_path, col_browse = st.columns([4, 1])
    with col_browse:
        st.write(""); st.write("")
        if st.button("BROWSE", key="btn_browse_cctv", width="stretch"):
            picked = pick_folder_dialog(st.session_state.folder_path, "Select CCTV Video Folder")
            if picked: st.session_state.folder_path = picked; st.rerun()
    with col_path:
        folder_input = st.text_input("CCTV Video Folder Path", value=st.session_state.folder_path, placeholder=r"D:\CCTV_Footage\Camera_01")
        st.session_state.folder_path = folder_input.strip().strip('"').strip("'")

    folder_path_obj = Path(st.session_state.folder_path) if st.session_state.folder_path else None
    discovered_videos = []
    if folder_path_obj and folder_path_obj.is_dir():
        try:
            discovered_videos = pipeline.find_videos(folder_path_obj)
            st.info(f"✅ Found **{len(discovered_videos)}** supported video(s) in `{folder_path_obj}` · Sampling at **{cfg_width}px** width every **{cfg_interval}s**")
        except Exception as exc: st.error(f"Error scanning folder: {exc}")

    # Mode 5 is fully DB-driven
    mode4_ready = True
    if selected_mode_key == "5":
        st.markdown("#### KNOWN FACES DATABASE STATUS")
        if not settings.FACE_YOLO_MODEL_PATH:
            mode4_ready = False
            st.error(f"Face weights `{settings.FACE_YOLO_MODEL_NAME}` were not found in `models/`. "
                     "Place the file there, then rebuild the database from the sidebar.")
        if not settings.FACE_DB_PATH.exists():
            mode4_ready = False
            st.error("Face database not found. Use **REBUILD FACE DATABASE** in the sidebar.")
        else:
            try:
                db = load_face_database(settings.FACE_DB_PATH)
                people = db.get("people", {})
                if not people:
                    mode4_ready = False
                    st.warning("Face database is empty. Add photos to `targets/<person_name>/` and rebuild.")
                else: st.success(f"Database loaded: **{len(people)}** known face(s) - {', '.join(people.keys())}")
            except Exception as e:
                mode4_ready = False
                st.error(f"Could not load face database: {e}")

    start_disabled = not (folder_path_obj and folder_path_obj.is_dir() and discovered_videos)
    if selected_mode_key == "5" and not mode4_ready: start_disabled = True
    
    col_btn_start, col_btn_stop = st.columns(2)
    with col_btn_start: start_btn = st.button("EXECUTE BATCH", type="primary", disabled=start_disabled, width="stretch")
    with col_btn_stop: stop_btn = st.button("TERMINATE/ABORT", type="secondary", width="stretch", help="Safely interrupt an active run and save partial JSON/Log data.")

    progress_bar = st.progress(0.0, text="Idle — Ready to start.")
    kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
    kpi_videos, kpi_frames, kpi_yolo, kpi_stage2 = kpi_c1.empty(), kpi_c2.empty(), kpi_c3.empty(), kpi_c4.empty()
    kpi_cache_detail = st.empty()

    live_col_img, live_col_log = st.columns([1, 1])
    with live_col_img:
        st.markdown("**LIVE FRAME INSPECTION**")
        live_frame_box = st.empty()
        live_frame_box.info("Frames analyzed by YOLO will appear here in real time.")
        status_msg_box = st.empty()
    with live_col_log:
        st.markdown("**LIVE PIPELINE CONSOLE & LOGS**")
        live_log_box = st.empty()

    def refresh_kpis(total_vids: int):
        done, frames = analytics.stats.videos_processed, analytics.stats.frames_extracted
        kpi_videos.metric("Videos Processed", f"{done} / {total_vids}")
        kpi_frames.metric("Frames Extracted", f"{frames}")

        def ms(t, f): return (t / f * 1000) if f > 0 else 0.0

        if selected_mode_key != "5":
            kpi_cache_detail.empty()

        if selected_mode_key == "F":
            f_avg = ms(analytics.stats.face_yolo_time, analytics.stats.face_yolo_frames)
            kpi_yolo.metric("Face YOLO Speed", f"{f_avg:.1f} ms/frame")
            kpi_stage2.metric("Mode", "Face Capture")

        elif selected_mode_key == "5":
            y_avg = ms(analytics.stats.yolo_time, analytics.stats.yolo_frames)
            a_avg = ms(analytics.stats.arc_time, analytics.stats.arc_frames)
            kpi_yolo.metric("YOLO Avg Speed", f"{y_avg:.1f} ms/frame")
            hits = analytics.stats.face_cache_hits
            misses = analytics.stats.face_cache_misses
            zero_face = analytics.stats.face_zero_detections
            cache_lookups = hits + misses
            if cache_lookups > 0:
                hit_rate = hits / cache_lookups * 100
                miss_rate = misses / cache_lookups * 100
                kpi_stage2.metric("ARC Avg Speed", f"{a_avg:.1f} ms/frame",
                                  delta=f"Hit {hit_rate:.0f}% | Miss {miss_rate:.0f}%")
            else:
                kpi_stage2.metric("ARC Avg Speed", f"{a_avg:.1f} ms/frame")
            # Zero-face detections are counted apart from hits/misses so an
            # expired entry (subject moved) is distinguishable from a subject
            # simply facing away.
            kpi_cache_detail.caption(
                f"Recognition cache — entries {analytics.stats.face_cache_size} | "
                f"lookups {cache_lookups} | face not found (0px) {zero_face}"
            )

        elif active_mode_meta["needs_qwen"]:
            y_avg = ms(analytics.stats.yolo_time, analytics.stats.yolo_frames)
            q_avg = ms(analytics.stats.qwen_time, analytics.stats.qwen_frames)
            kpi_yolo.metric("YOLO Avg Speed", f"{y_avg:.1f} ms/frame")
            kpi_stage2.metric("VLM Avg Speed", f"{q_avg:.1f} ms/frame")

        else:
            y_avg = ms(analytics.stats.yolo_time, analytics.stats.yolo_frames)
            kpi_yolo.metric("YOLO Avg Speed", f"{y_avg:.1f} ms/frame")
            kpi_stage2.metric("Mode", "YOLO-Only")

    refresh_kpis(len(discovered_videos))

    if start_btn:
        if active_mode_meta["needs_qwen"]:
            lm_ok, lm_msg = check_lm_studio_status()
            if not lm_ok: st.error(f"Cannot start: LM Studio is not ready ({lm_msg}). Please start the local server."); st.stop()

        st.session_state.log_lines = []
        start_ts = time.time()
        start_dt = datetime.fromtimestamp(start_ts)
        analytics.stats.reset()
        cli._save_last_folder(folder_path_obj)
        total_vids = len(discovered_videos)
        buckets = {}

        timestamp_str = start_dt.strftime('%Y%m%d_%H%M%S')
        json_filename = f"run_{timestamp_str}.json"
        log_filename = f"run_{timestamp_str}.log"
        settings.RUN_LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_path = settings.RUN_LOGS_DIR / log_filename
        json_path = settings.RUN_LOGS_DIR / json_filename

        with open(log_path, "w", encoding="utf-8") as lf: lf.write(f"=== NVR VISION AI PIPELINE RUN STARTED: {start_dt.isoformat()} ===\n")

        orig_cprint = banner.cprint
        orig_banner_cprint = banner.cprint
        orig_cli_cprint = cli.cprint
        orig_pipeline_cprint = pipeline.cprint
        orig_vlm_cprint = vlm.cprint
        orig_analytics_cprint = analytics.cprint
        orig_person_detector_yolo_detect = person_detector.yolo_detect_person
        orig_pipeline_yolo_detect = pipeline.yolo_detect_person
        orig_save_person_crop = getattr(pipeline, "_save_person_crop", None)
        had_save_person_crop = hasattr(pipeline, "_save_person_crop")
        gender_matches_dir = settings.LOGS_DIR / "gender_person_matches"
        gender_crop_counter = {"count": 0}

        def ui_cprint(text, color="", bold=False):
            orig_cprint(text, color=color, bold=bold)
            clean = ANSI_ESCAPE_RE.sub("", str(text))
            st.session_state.log_lines.append(clean)
            live_log_box.code("\n".join(st.session_state.log_lines[-32:]) or "Starting...", language="text")
            with open(log_path, "a", encoding="utf-8") as lf: lf.write(clean + "\n")
            done = min(analytics.stats.videos_processed, total_vids)
            progress_bar.progress(min((done / total_vids) if total_vids > 0 else 0.0, 1.0), text=f"Processing batch: {done}/{total_vids} videos completed...")
            refresh_kpis(total_vids)

        def ui_save_person_crop(pil_image, box, matches_dir, video_stem, frame_idx, conf):
            if matches_dir is None: return None
            try:
                matches_path = Path(matches_dir); matches_path.mkdir(parents=True, exist_ok=True)
                frame_rgb = np.array(pil_image.convert("RGB"))
                crop_rgb = pipeline._crop_person(frame_rgb, np.asarray(box))
                if crop_rgb.size == 0: return None
                conf_val = float(conf) if conf is not None else 0.0
                out_path = matches_path / f"{video_stem}_f{int(frame_idx):02d}_{conf_val:.2f}.jpg"
                Image.fromarray(crop_rgb).save(str(out_path), format="JPEG", quality=int(snapshot_jpeg_quality))
                return out_path
            except Exception:
                if orig_save_person_crop is not None: return orig_save_person_crop(pil_image, box, matches_dir, video_stem, frame_idx, conf)
                return None

        def ui_yolo_detect(pil_image, model):
            person_found, conf, elapsed, best_box = orig_person_detector_yolo_detect(pil_image, model)
            try:
                dets_for_draw = []
                if person_found and best_box is not None: dets_for_draw.append({"box": best_box, "conf": float(conf)})
                annotated = draw_yolo_boxes(pil_image, dets_for_draw)
                n_dets = len(dets_for_draw)
                live_frame_box.image(annotated, caption=f"Frame #{analytics.stats.yolo_frames} ({pil_image.width}x{pil_image.height}px) | Detections: {n_dets}", width="stretch")
                if selected_mode_key in ("3", "4") and dets_for_draw:
                    gender_matches_dir.mkdir(parents=True, exist_ok=True)
                    box, box_conf = extract_box_and_conf(dets_for_draw[0])
                    if box is not None:
                        gender_crop_counter["count"] += 1
                        ui_save_person_crop(pil_image, box, gender_matches_dir, f"mode{selected_mode_key}_vid{analytics.stats.videos_processed + 1}", gender_crop_counter["count"], box_conf or 0.0)
            except Exception: pass
            refresh_kpis(total_vids)
            return (person_found, conf, elapsed, best_box)

        status_msg_box.info(f"Loading {yolo_model_choice} and executing Mode {selected_mode_key} batch...")
        run_finished = False
        active_matches_dir = None

        # Modes 5 and F call the face detector directly, so the person-detector
        # patch above never sees them. This proxy wraps whatever
        # face.load_face_detector() returns (and pipeline's imported copy, which
        # is a separate binding) and mirrors every face inference into the live
        # frame box.
        orig_face_load_detector = face.load_face_detector
        orig_pipeline_load_detector = getattr(pipeline, "load_face_detector", None)

        class UIFaceProxy:
            def __init__(self, real_model):
                self.real_model = real_model
                self.calls = 0

            def __call__(self, *args, **kwargs):
                results = self.real_model(*args, **kwargs)
                self.calls += 1
                try:
                    source = args[0] if args else kwargs.get("source")
                    pil_image = source
                    # Mode 5 hands over BGR person crops, Mode F a PIL frame.
                    if isinstance(source, np.ndarray) and source.size:
                        pil_image = Image.fromarray(source[:, :, ::-1])
                    if pil_image is not None and hasattr(pil_image, "width"):
                        res = results[0]
                        dets_for_draw = []
                        if res.boxes is not None and len(res.boxes) > 0:
                            xyxy = res.boxes.xyxy.cpu().numpy()
                            confs = res.boxes.conf.cpu().numpy()
                            for i in range(len(xyxy)):
                                dets_for_draw.append({"box": xyxy[i], "conf": float(confs[i])})

                        annotated = draw_yolo_boxes(pil_image, dets_for_draw)
                        n_dets = len(dets_for_draw)
                        live_frame_box.image(
                            annotated,
                            caption=f"Face Frame #{self.calls} | Faces: {n_dets}",
                            width="stretch",
                        )
                except Exception:
                    pass
                refresh_kpis(total_vids)
                return results

            def __getattr__(self, name):
                return getattr(self.real_model, name)

        try:
            banner.cprint = cli.cprint = pipeline.cprint = vlm.cprint = analytics.cprint = ui_cprint
            person_detector.yolo_detect_person = pipeline.yolo_detect_person = ui_yolo_detect
            if orig_save_person_crop is not None: pipeline._save_person_crop = ui_save_person_crop

            # Install the face proxy and drop any detector cached before the
            # patch, otherwise the run would keep using the raw model.
            face.load_face_detector = lambda *a, **kw: UIFaceProxy(orig_face_load_detector(*a, **kw))
            if orig_pipeline_load_detector is not None:
                pipeline.load_face_detector = lambda *a, **kw: UIFaceProxy(orig_pipeline_load_detector(*a, **kw))
            if hasattr(cli, "_face_detector_cache"): cli._face_detector_cache = None
            face._FACE_DETECTOR_CACHE = None

            yolo_model = load_selected_yolo_model(yolo_model_choice)
            status_msg_box.empty()
            
            # Build context (Mode 5 uses the known-faces DB; Mode F saves face crops)
            context = None
            if selected_mode_key == "5":
                context = cli._build_target_context([]) # Empty list signals DB mode
                if not context: st.error("Failed to build target context — DB might be missing.")
            elif selected_mode_key in ("1", "2", "F"):
                if selected_mode_key == "F" and active_mode_meta["pipeline_fn"] is not check_video_face_capture:
                    st.error("Mode F is not bound to the face capture pipeline. Check src/cli.py.")
                    st.stop()
                mode_arg_crop = resolve_cli_mode_arg(selected_mode_key, cli._build_crop_context)
                context = cli._build_crop_context(mode_arg_crop)
            else: context = {}

            if context is not None:
                active_matches_dir = extract_matches_dir_from_context(context, selected_mode_key)
                if clear_gallery_on_run:
                    clear_directory_images(active_matches_dir)
                    if selected_mode_key == "2": clear_directory_images(settings.LOGS_DIR / "yolo_person_matches"); clear_directory_images(settings.LOGS_DIR / "matches" / "yolo_person_matches")
                    elif selected_mode_key == "1": clear_directory_images(settings.LOGS_DIR / "person_matches"); clear_directory_images(settings.LOGS_DIR / "matches" / "person_matches")
                    elif selected_mode_key in ("3", "4"): clear_directory_images(gender_matches_dir)
                    elif selected_mode_key == "F": clear_directory_images(settings.LOGS_DIR / "face_captures")
                    clear_dashboard_caches()
                # --- Cold-start warm-up (before the batch) -----------------
                # Pay each model's first inference on a dummy frame, then zero
                # the counters. Otherwise the 3-7 s CUDA/ONNX init lands on
                # video 1 frame 1 and shows up as a ~7000 ms ARC average.
                warm_detector = context.get("face_detector")
                warm_arcface = context.get("arcface_model")
                if selected_mode_key == "F" and warm_detector is None:
                    try:
                        warm_detector = face.load_face_detector()
                    except Exception as e:
                        banner.cprint(f"Warm-up: face detector unavailable ({e})", banner.C.DIM)
                if selected_mode_key in ("5", "F") or yolo_model is not None:
                    status_msg_box.info("Warming up models...")
                    warm_up_inference(
                        yolo_model=yolo_model,
                        face_detector=warm_detector,
                        arcface_model=warm_arcface if selected_mode_key == "5" else None,
                    )
                    analytics.stats.reset()
                    status_msg_box.empty()

                mode_arg_batch = resolve_cli_mode_arg(selected_mode_key, cli._run_batch)
                buckets = cli._run_batch(folder_path_obj, yolo_model, mode_arg_batch, context)
                if buckets is None: buckets = {}
                run_finished = True
        except Exception as e:
            with open(log_path, "a", encoding="utf-8") as lf: lf.write(f"\n[SYSTEM] Run failed: {type(e).__name__}: {e}\n")
            st.error(f"Run failed: {type(e).__name__}: {e}")
        finally:
            end_ts = time.time()
            try:
                run_payload = {
                    "started_at": start_dt.isoformat(), "ended_at": datetime.fromtimestamp(end_ts).isoformat(),
                    "mode": selected_mode_key, "folder": str(folder_path_obj),
                    "delete_mode": False if cli._mode_never_deletes(active_mode_meta) else bool(delete_files_toggle),
                    "qwen_model": settings.LM_STUDIO_MODEL if active_mode_meta["needs_qwen"] else None,
                    "yolo_model": yolo_model_choice, "frame_config": dict(active_mode_meta["frame_config"]),
                    "total_videos": total_vids, "buckets": buckets, "wall_clock_seconds": end_ts - start_ts,
                    "yolo": {"frames": analytics.stats.yolo_frames, "seconds": analytics.stats.yolo_time},
                }
                if analytics.stats.qwen_frames > 0:
                    run_payload["qwen"] = {"frames": analytics.stats.qwen_frames, "seconds": analytics.stats.qwen_time, "prompt_tokens": analytics.stats.qwen_prompt_tokens, "completion_tokens": analytics.stats.qwen_completion_tokens, "total_tokens": analytics.stats.qwen_total_tokens}
                if active_mode_meta["needs_target"]:
                    run_payload["face_and_hair"] = {"faces_detected": analytics.stats.faces_detected, "face_matches_found": analytics.stats.matches_found, "hair_matches_found": analytics.stats.hair_matches_found, "matches_dir": str(active_matches_dir) if active_matches_dir else ""}
                if analytics.stats.face_cache_hits + analytics.stats.face_cache_misses > 0:
                    run_payload["recognition_throttle"] = {
                        "cache_hits": analytics.stats.face_cache_hits,
                        "cache_misses": analytics.stats.face_cache_misses,
                        "cache_size": analytics.stats.face_cache_size,
                        "face_zero_detections": analytics.stats.face_zero_detections,
                        "hit_rate_pct": round(analytics.stats.face_cache_hits / (analytics.stats.face_cache_hits + analytics.stats.face_cache_misses) * 100, 1),
                    }
                if active_matches_dir is not None: run_payload["crops"] = {"matches_dir": str(active_matches_dir)}

                json_path.write_text(json.dumps(run_payload, indent=4), encoding="utf-8")
                with open(log_path, "a", encoding="utf-8") as lf: lf.write(f"=== RUN ENDED AT {datetime.fromtimestamp(end_ts).isoformat()} ===\n")
                st.session_state.selected_run_json_name = json_filename
                if active_matches_dir is not None: st.session_state.run_crop_dirs[json_filename] = str(active_matches_dir)
            finally:
                banner.cprint = orig_banner_cprint
                cli.cprint = orig_cli_cprint
                pipeline.cprint = orig_pipeline_cprint
                vlm.cprint = orig_vlm_cprint
                analytics.cprint = orig_analytics_cprint
                person_detector.yolo_detect_person = orig_person_detector_yolo_detect
                pipeline.yolo_detect_person = orig_pipeline_yolo_detect
                face.load_face_detector = orig_face_load_detector
                if orig_pipeline_load_detector is not None:
                    pipeline.load_face_detector = orig_pipeline_load_detector
                # Never leave a proxy sitting in a cache after the run.
                if hasattr(cli, "_face_detector_cache"): cli._face_detector_cache = None
                face._FACE_DETECTOR_CACHE = None
                if had_save_person_crop: pipeline._save_person_crop = orig_save_person_crop
                else:
                    try: delattr(pipeline, "_save_person_crop")
                    except AttributeError: pass
                clear_dashboard_caches()
                progress_bar.progress(1.0, text="Pipeline sequence finalized.")
            if run_finished: st.success("✅ Sequence finished! The **Results & Crop Gallery** tab has been automatically refreshed.")

# -----------------------------------------------------------------------------
# TAB 1.5: LIVE NVR FEED
# -----------------------------------------------------------------------------
with tab_live:
    st.subheader("LIVE NVR CAMERA STREAM")
    st.info("This streams live video from your NVR and runs YOLO in real-time.")
    col_nvr, col_ch, col_btn = st.columns([2, 1, 1])
    with col_nvr: nvr_choice = st.selectbox("Select NVR", ["NVR 1 (5-Series)", "NVR 2 (4-Series)"])
    with col_ch: ch_num = st.number_input("Channel (1-32)", min_value=1, max_value=32, value=1)
    with col_btn:
        st.write(""); st.write("")
        start_live = st.checkbox("START LIVE STREAM", value=False)
        
    face_overlay_toggle = st.checkbox(
        "ENABLE FACE RECOGNITION OVERLAY", value=False,
        help="Labels people with their known-face identity. Requires YOLOv8-Face weights and a built database.",
    )

    # Fail loudly in the UI, never with a raw traceback.
    if face_overlay_toggle:
        if not settings.FACE_YOLO_MODEL_PATH:
            st.error(f"Face weights `{settings.FACE_YOLO_MODEL_NAME}` were not found in `models/`. "
                     "The stream will run with person detection only.")
        elif not settings.FACE_DB_PATH.exists():
            st.warning("No face database found. Rebuild it from the sidebar to enable known-face labels.")

    if start_live:
        if "1" in nvr_choice:
            ip = os.getenv("NVR1_IP", "192.168.1.110"); user = os.getenv("NVR1_USER", "admin"); pwd = os.getenv("NVR1_PASS", "").replace("@", "%40")
        else:
            ip = os.getenv("NVR2_IP", "192.168.1.111"); user = os.getenv("NVR2_USER", "admin"); pwd = os.getenv("NVR2_PASS", "").replace("@", "%40")
        active_url = f"rtsp://{user}:{pwd}@{ip}:554/cam/realmonitor?channel={ch_num}&subtype=1"
        st.warning(f"Connecting to {nvr_choice}, Channel {ch_num}...")

        yolo_live_model = load_selected_yolo_model(yolo_model_choice)

        # The overlay is optional infrastructure: any failure here degrades to
        # plain person detection instead of taking the stream down.
        face_db_live, face_det_live, face_arc_live = None, None, None
        if face_overlay_toggle and settings.FACE_YOLO_MODEL_PATH and settings.FACE_DB_PATH.exists():
            try:
                candidate_db = load_face_database(settings.FACE_DB_PATH)
                if candidate_db.get("people"): face_db_live = candidate_db
                else: st.warning("Face database is empty - overlay disabled.")
            except Exception as exc:
                st.error(f"Could not load face database: {exc}")

            if face_db_live is not None:
                try:
                    with st.spinner("Loading face models..."):
                        face_det_live, face_arc_live = load_face_models_cached(str(settings.FACE_YOLO_MODEL_PATH))
                except Exception as exc:
                    st.error(f"Face models unavailable - streaming with person detection only. ({exc})")
                    face_db_live, face_det_live, face_arc_live = None, None, None

        webrtc_streamer(
            key=f"live-nvr-feed-{ip}-{ch_num}",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: RTSPYoloProcessor(
                active_url, yolo_live_model,
                face_db=face_db_live,
                face_overlay=face_overlay_toggle,
                face_detector=face_det_live,
                arcface_model=face_arc_live,
            ),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )
        if face_overlay_toggle and face_db_live is None:
            st.caption("Face overlay inactive for this stream - showing person detections only.")
    else: st.info("Check the box above to start the live feed.")

# -----------------------------------------------------------------------------
# TAB 1.75: LIVE AI ALERTS
# -----------------------------------------------------------------------------
with tab_alerts:
    st.subheader("BACKGROUND MOTION AI ALERTS")
    if "bg_process" not in st.session_state: st.session_state.bg_process = None
    cleanup_live_frames = st.checkbox("Auto-clean live frames (older than 10s)", value=True)
    bg_log_path = settings.LOGS_DIR / "alerts" / "background_ai_console.log"
    settings.LOGS_DIR.joinpath("alerts").mkdir(parents=True, exist_ok=True)

    col_start, col_stop, col_refresh = st.columns(3)
    with col_start:
        start_disabled = st.session_state.bg_process is not None and st.session_state.bg_process.poll() is None
        if st.button("INITIALIZE BACKGROUND AI", type="primary", disabled=start_disabled, width="stretch"):
            with open(bg_log_path, "w", encoding="utf-8") as f: f.write("=== STARTING BACKGROUND AI SERVICE ===\n")
            cmd = [sys.executable, "-u", "services/background_ai.py"]
            if not cleanup_live_frames: cmd.append("--no-clean")
            st.session_state.bg_process = subprocess.Popen(cmd, stdout=open(bg_log_path, "a", encoding="utf-8"), stderr=subprocess.STDOUT, cwd=str(_PROJECT_ROOT))
            clear_dashboard_caches()
            st.success("Background AI Started!"); time.sleep(1); st.rerun()
    with col_stop:
        stop_disabled = st.session_state.bg_process is None or st.session_state.bg_process.poll() is not None
        if st.button("TERMINATE/ABORT", type="secondary", disabled=stop_disabled, width="stretch"):
            if st.session_state.bg_process:
                st.session_state.bg_process.terminate()
                st.session_state.bg_process = None
                with open(bg_log_path, "a", encoding="utf-8") as f: f.write("\n=== BACKGROUND AI STOPPED BY USER ===\n")
            clear_dashboard_caches()
            st.warning("Background AI Stopped."); time.sleep(1); st.rerun()
    with col_refresh:
        if st.button("REFRESH", width="stretch"):
            clear_dashboard_caches()
            st.rerun()

    render_alerts_monitor(bg_log_path)

# -----------------------------------------------------------------------------
# TAB 2: RESULTS & CROP GALLERY
# -----------------------------------------------------------------------------
with tab_results:
    run_jsons = list_run_jsons()
    if not run_jsons: st.info("No run logs found in `logs/run_logs/` yet. Run a batch first!")
    else:
        json_names = [p.name for p in run_jsons]
        default_idx = json_names.index(st.session_state.selected_run_json_name) if st.session_state.selected_run_json_name in json_names else 0
        top_sel_col, top_refresh_col = st.columns([5, 1])
        with top_refresh_col:
            st.write(""); st.write("")
            if st.button("REFRESH LATEST", width="stretch"):
                clear_dashboard_caches()
                st.session_state.selected_run_json_name = run_jsons[0].name; st.rerun()
        with top_sel_col:
            chosen_json_name = st.selectbox("Select Run Summary to Inspect", options=json_names, index=default_idx, format_func=lambda n: f"{n} ({datetime.fromtimestamp((settings.RUN_LOGS_DIR / n).stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')})")
            st.session_state.selected_run_json_name = chosen_json_name
        selected_json_path = settings.RUN_LOGS_DIR / chosen_json_name
        try: run_data = load_json_file_cached(str(selected_json_path), _safe_mtime_ns(selected_json_path))
        except Exception as exc: st.error(f"Could not load run summary: {exc}"); run_data = {}

        m1, m2, m3, m4 = st.columns(4)
        mode_val = get_mode_number(run_data.get("mode", "N/A"))
        m1.metric("Mode", f"Mode {mode_val}" if mode_val != "N/A" else "N/A")
        m2.metric("Total Videos", run_data.get("total_videos", 0))
        m3.metric("Wall Clock Time", f"{run_data.get('wall_clock_seconds', 0):.1f}s")
        m4.metric("Delete Mode", "LIVE DELETE" if run_data.get("delete_mode") else "Safe Dry-Run")

        st.markdown("##### AI PERFORMANCE SUMMARY")
        pm1, pm2, pm3, pm4 = st.columns(4)
        yolo_data, qwen_data = run_data.get("yolo", {}) or {}, run_data.get("qwen", {}) or {}
        y_seconds = yolo_data.get("seconds", yolo_data.get("total_seconds", 0.0)); y_frames = yolo_data.get("frames", yolo_data.get("frames_analyzed", 0))
        q_seconds = qwen_data.get("seconds", qwen_data.get("total_seconds", 0.0)); q_frames = qwen_data.get("frames", qwen_data.get("frames_analyzed", 0))
        pm1.metric("YOLO Time", f"{float(y_seconds):.1f}s"); pm2.metric("YOLO Frames", int(y_frames))
        pm3.metric("LM Studio Time", f"{float(q_seconds):.1f}s"); pm4.metric("LM Studio Tokens", int(qwen_data.get("total_tokens", 0)))

        buckets = run_data.get("buckets", {})
        if isinstance(buckets, dict) and buckets:
            st.markdown("#### CLASSIFICATION BUCKETS")
            b_cols = st.columns(len(buckets))
            for idx, (b_name, b_items) in enumerate(buckets.items()):
                b_cols[idx].metric(b_name.replace("_", " ").title(), len(b_items) if isinstance(b_items, list) else int(b_items))
            for b_name, b_items in buckets.items():
                if isinstance(b_items, list) and b_items:
                    with st.expander(f"📋 {b_name.replace('_', ' ').title()} ({len(b_items)} videos)", expanded=False):
                        st.code("\n".join(str(Path(run_data.get("folder", "")) / item) if not Path(str(item)).is_absolute() else str(item) for item in b_items), language="text")

        st.divider(); st.markdown("#### SAVED PERSON & FACE MATCH SNAPSHOTS")
        crop_files = find_crops_for_run(run_data, json_filename=chosen_json_name)
        if not crop_files: st.info("No saved snapshots found for this run.")
        else:
            filter_col, grid_col, limit_col = st.columns([3, 1, 1])
            with filter_col: crop_filter = st.text_input("Filter snapshots by filename / video stem", "")
            with grid_col: cols_per_row = st.slider("Grid Columns", 2, 8, 5)
            with limit_col: max_display = st.number_input("Max Shown", 20, 500, 120, 20)
            filtered_crops = [c for c in crop_files if crop_filter.lower() in c.name.lower()]
            st.caption(f"Showing **{min(len(filtered_crops), int(max_display))}** of **{len(filtered_crops)}** snapshot(s) from `{crop_files[0].parent}`")
            
            grid = st.columns(cols_per_row)
            for idx, crop_path in enumerate(filtered_crops[: int(max_display)]):
                with grid[idx % cols_per_row]: 
                    img_bytes = safe_image(crop_path)
                    if img_bytes: st.image(img_bytes, caption=crop_path.name, width="stretch")
                        
            hair_csv_path = crop_files[0].parent / "hair_stats.csv"
            if hair_csv_path.exists():
                st.divider(); st.markdown("#### MODE 5 HAIR COLOR TELEMETRY (`hair_stats.csv`)")
                csv_text = read_text_file_cached(str(hair_csv_path), _safe_mtime_ns(hair_csv_path))
                st.dataframe(list(csv.DictReader(io.StringIO(csv_text))), width="stretch")

# -----------------------------------------------------------------------------
# TAB 3: HISTORICAL RUNS
# -----------------------------------------------------------------------------
with tab_history:
    st.subheader("HISTORICAL BATCH PERFORMANCE (`logs/run_logs/`)")
    all_jsons = list_run_jsons()
    if not all_jsons: st.info("No historical JSON summaries found yet.")
    else:
        rows = []
        for jf in all_jsons:
            try:
                d = load_json_file_cached(str(jf), _safe_mtime_ns(jf)); yb, qb = d.get("yolo", {}) or {}, d.get("qwen", {}) or {}
                y_frames = yb.get("frames", yb.get("frames_analyzed", 0)); y_seconds = yb.get("seconds", yb.get("total_seconds", yb.get("time_s", 0.0)))
                q_frames = qb.get("frames", qb.get("frames_analyzed", 0))
                rows.append({
                    "Run File": jf.name, "Started At": d.get("started_at", ""), "Mode": get_mode_number(d.get("mode", "")),
                    "Folder": d.get("folder", ""), "Videos": d.get("total_videos", 0), "Wall Time (s)": round(float(d.get("wall_clock_seconds", 0.0)), 2),
                    "YOLO Model": d.get("yolo_model", ""), "YOLO Frames": y_frames, "YOLO Time (s)": round(float(y_seconds), 2),
                    "Qwen Frames": q_frames, "Qwen Tokens": qb.get("total_tokens", 0), "Delete Mode": d.get("delete_mode", False),
                })
            except Exception: continue
        st.dataframe(rows, width="stretch")
        st.divider(); st.markdown("#### VIEW TERMINAL LOGS FOR A SPECIFIC RUN")
        selected_hist_json = st.selectbox("Select a Run to view its console log:", options=[j.name for j in all_jsons], format_func=lambda n: f"{n} ({datetime.fromtimestamp((settings.RUN_LOGS_DIR / n).stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')})")
        if selected_hist_json:
            log_file_path = settings.RUN_LOGS_DIR / selected_hist_json.replace(".json", ".log")
            if log_file_path.exists(): st.text_area("Console Log Output", read_text_file_cached(str(log_file_path), _safe_mtime_ns(log_file_path)), height=450, disabled=True)
            else: st.warning(f"No corresponding .log file found for `{selected_hist_json}`")

# -----------------------------------------------------------------------------
# TAB 4: SINGLE-VIDEO INSPECTOR
# -----------------------------------------------------------------------------
with tab_inspector:
    st.subheader("INTERACTIVE SINGLE-VIDEO FRAME & YOLO TESTER")
    if not discovered_videos: st.info("Select a valid CCTV video folder in the **Run Pipeline** tab first.")
    else:
        chosen_vid = st.selectbox("Choose a Video to Inspect", discovered_videos, format_func=lambda p: p.name)
        if chosen_vid.suffix.lower() in (".mp4", ".mov", ".mkv"):
            with st.expander("▶️ Built-in Video Player Preview", expanded=False): st.video(str(chosen_vid))
            
        if st.button("STREAM FRAMES AND RUN YOLO"):
            with st.spinner(f"Streaming frames from {chosen_vid.name} at {cfg_width}px width..."):
                dur = video.get_video_duration(chosen_vid)
                frame_cfg = active_mode_meta["frame_config"]
                plan = pipeline._compute_frame_plan(dur, frame_cfg) if dur is not None else None
                if dur is None or plan is None:
                    st.error(f"Could not read `{chosen_vid.name}`. FFmpeg/ffprobe may be missing, or the file is not a supported video. No analysis was run.")
                else:
                    num_frames, interval = plan
                    st.write(f"**Duration:** `{dur:.1f}s` · **Planned Frames:** `{num_frames}` (every `{interval:.1f}s` at `{frame_cfg['width']}px` width)")

                    yolo_model = load_selected_yolo_model(yolo_model_choice)
                    frames_grid = st.columns(3); total_detections = 0

                    for idx, jpeg_bytes in enumerate(video.stream_frames(chosen_vid, num_frames, interval, frame_cfg["width"])):
                        pil_frame = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
                        person_found, conf, elapsed, best_box = person_detector.yolo_detect_person(pil_frame, yolo_model)

                        dets_for_draw = []
                        if person_found and best_box is not None: dets_for_draw.append({"box": best_box, "conf": float(conf)})
                        num_dets = len(dets_for_draw); total_detections += num_dets

                        boxed = draw_yolo_boxes(pil_frame, dets_for_draw)
                        with frames_grid[idx % 3]: st.image(boxed, caption=f"Frame {idx + 1} (~{idx * interval:.1f}s) | {pil_frame.width}x{pil_frame.height}px — {num_dets} person(s)", width="stretch")
                    st.success(f"Inspection complete for `{chosen_vid.name}`: detected {total_detections} person(s) across {num_frames} sampled frame(s).")

# -----------------------------------------------------------------------------
# TAB 7: NVR PLAYBACK & ANALYSIS
# -----------------------------------------------------------------------------
with tab_playback:
    st.subheader("RECORDED NVR CLIP PLAYBACK & AI ANALYSIS")
    st.caption("Search a Dahua NVR channel by date, download a clip, convert it to MP4, then run any existing AI analysis mode.")

    st.markdown("### 1. Select NVR and Recording")
    playback_nvr = st.selectbox("NVR Device", ["NVR 1", "NVR 2"], key="playback_nvr")
    env_prefix = "NVR1" if playback_nvr == "NVR 1" else "NVR2"
    playback_ip = os.getenv(f"{env_prefix}_IP", "").strip()
    playback_user = os.getenv(f"{env_prefix}_USER", "").strip()
    playback_pass = os.getenv(f"{env_prefix}_PASS", "")
    playback_credentials_ok = bool(playback_ip and playback_user and playback_pass)

    if playback_credentials_ok: st.caption(f"Configured endpoint: `{playback_ip}` · user `{playback_user}`")
    else: st.error(f"Missing NVR credentials. Set `{env_prefix}_IP`, `{env_prefix}_USER`, and `{env_prefix}_PASS` in the project `.env` file.")

    playback_col_channel, playback_col_date = st.columns(2)
    with playback_col_channel: playback_channel = st.number_input("NVR Channel", min_value=1, max_value=32, value=1, step=1, key="playback_channel")
    with playback_col_date: playback_date = st.date_input("Recording Date", value=date.today() - timedelta(days=1), key="playback_date")

    # Reset before the time widgets are created: Streamlit forbids assigning a
    # widget's session-state key later in the same script run.
    playback_source_key = (playback_nvr, int(playback_channel), playback_date.isoformat())
    if st.session_state.get("playback_source_key") != playback_source_key:
        st.session_state.playback_source_key = playback_source_key
        st.session_state.playback_clips = []
        st.session_state.playback_has_searched = False
        st.session_state.playback_clip_idx = 0
        st.session_state.playback_mp4_path = None
        st.session_state.playback_result = None
        st.session_state.playback_time_range = None
        st.session_state.playback_start_time = "00:00"
        st.session_state.playback_end_time = "23:59"

    playback_col_start, playback_col_end = st.columns(2)
    with playback_col_start:
        playback_start_time = st.text_input(
            "Start Time (HH:MM)",
            key="playback_start_time",
            help="Leave as 00:00 to start from midnight.",
        )
    with playback_col_end:
        playback_end_time = st.text_input(
            "End Time (HH:MM)",
            key="playback_end_time",
            help="Leave as 23:59 to search the whole day.",
        )

    quick_cols = st.columns([1, 1, 1, 1])
    with quick_cols[0]:
        st.button("Full Day", key="qp_full", width="stretch",
                  on_click=_set_playback_range, args=("00:00", "23:59"))
    with quick_cols[1]:
        st.button("Morning (6-12)", key="qp_morning", width="stretch",
                  on_click=_set_playback_range, args=("06:00", "12:00"))
    with quick_cols[2]:
        st.button("Afternoon (12-18)", key="qp_afternoon", width="stretch",
                  on_click=_set_playback_range, args=("12:00", "18:00"))
    with quick_cols[3]:
        st.button("Evening (18-24)", key="qp_evening", width="stretch",
                  on_click=_set_playback_range, args=("18:00", "23:59"))

    search_playback = st.button("SEARCH RECORDINGS", type="primary", width="stretch", disabled=not playback_credentials_ok, key="playback_search_btn")
    auto_search_playback = st.session_state.pop("playback_auto_search", False)
    if (search_playback or auto_search_playback) and playback_credentials_ok:
        st.session_state.playback_clips = []
        st.session_state.playback_has_searched = True
        st.session_state.playback_clip_idx = 0
        st.session_state.playback_mp4_path = None
        st.session_state.playback_result = None
        st.session_state.pop("playback_clip_select", None)
        try:
            with st.spinner(
                f"Searching {playback_nvr} ch {playback_channel} on {playback_date} "
                f"({playback_start_time}–{playback_end_time})..."
            ):
                clips = nvr_playback.find_recordings(
                    playback_ip, int(playback_channel), playback_date.isoformat(),
                    playback_user, playback_pass,
                    start_time=playback_start_time or None,
                    end_time=playback_end_time or None,
                )
            st.session_state.playback_clips = clips
            st.session_state.playback_time_range = (playback_start_time, playback_end_time)
        except Exception as exc:
            st.error(f"Recording search failed: {exc}")

    if st.session_state.playback_has_searched:
        playback_clips = st.session_state.playback_clips
        if not playback_clips: st.info("No recordings were returned for that NVR, channel, date, and time window.")
        else:
            time_range = st.session_state.get("playback_time_range")
            if time_range:
                st.success(
                    f"Found **{len(playback_clips)}** recording(s) on {playback_date} "
                    f"between **{time_range[0]}** and **{time_range[1]}** (laptop-local)."
                )
            else:
                st.success(f"Found {len(playback_clips)} recording(s). Times are laptop-local.")
            clip_labels = [f"{clip['start']}  →  {clip['end']}" for clip in playback_clips]
            selected_clip_idx = st.selectbox("Select Recording", options=list(range(len(playback_clips))), format_func=lambda i: clip_labels[i], index=min(int(st.session_state.playback_clip_idx), len(playback_clips) - 1), key="playback_clip_select")
            st.session_state.playback_clip_idx = int(selected_clip_idx)
            selected_clip = playback_clips[int(selected_clip_idx)]

            col_dl_single, col_dl_all = st.columns(2)
            with col_dl_single:
                if st.button("DOWNLOAD SELECTED CLIP", width="stretch", key="playback_download_btn"):
                    try:
                        with st.spinner(f"Downloading {selected_clip['start']} → {selected_clip['end']}..."):
                            mp4_path = nvr_playback.download_and_convert(playback_ip, int(playback_channel), selected_clip["start"], selected_clip["end"], playback_user, playback_pass)
                        st.session_state.playback_mp4_path = str(mp4_path)
                        st.session_state.playback_result = None
                        st.success(f"Downloaded: `{Path(mp4_path).name}`")
                    except Exception as exc: st.error(f"Download failed: {exc}")
            with col_dl_all:
                if len(playback_clips) > 1:
                    if st.button(f"⬇️ Download All {len(playback_clips)} Filtered Clips", width="stretch", key="playback_download_all_btn"):
                        progress_text = st.empty(); progress_bar = st.progress(0); success_count = 0; error_count = 0
                        for i, clip in enumerate(playback_clips):
                            progress_text.info(f"Downloading {i+1}/{len(playback_clips)}: {clip['start']}...")
                            progress_bar.progress((i + 1) / len(playback_clips))
                            try:
                                nvr_playback.download_and_convert(playback_ip, int(playback_channel), clip["start"], clip["end"], playback_user, playback_pass)
                                success_count += 1
                            except Exception: error_count += 1
                        progress_text.empty(); progress_bar.empty()
                        if error_count > 0: st.warning(f"Batch download complete: {success_count} succeeded, {error_count} failed.")
                        else: st.success(f"Batch download complete: All {success_count} clips downloaded successfully.")

    st.divider()
    st.markdown("### 2. Preview and Analyze")
    playback_mp4 = Path(st.session_state.playback_mp4_path) if st.session_state.get("playback_mp4_path") else None
    
    if playback_mp4 is None or not playback_mp4.exists(): st.info("Download a recording above to preview it and run AI analysis.")
    else:
        st.video(str(playback_mp4))
        try: size_mb = playback_mp4.stat().st_size / (1024 * 1024); st.caption(f"`{playback_mp4.name}` · {size_mb:.1f} MB")
        except OSError: st.caption(f"`{playback_mp4.name}`")

        playback_mode_key = st.selectbox("AI Analysis Mode", options=list(MODE_DEFINITIONS.keys()), format_func=mode_label, index=4 if "5" in MODE_DEFINITIONS else 0, key="playback_mode")
        playback_mode = MODE_DEFINITIONS[playback_mode_key]
        st.caption(playback_mode.get("description", ""))

        if playback_mode.get("needs_target"):
            st.markdown("**KNOWN FACES DATABASE**")
            if not settings.FACE_YOLO_MODEL_PATH:
                st.error(f"Face weights `{settings.FACE_YOLO_MODEL_NAME}` not found in `models/`.")
            if not settings.FACE_DB_PATH.exists(): st.error("Known Faces Database not found. Build it first.")
            else: st.caption("Matching runs against every person stored in the database.")

        if st.button("RUN AI ANALYSIS", type="primary", width="stretch", disabled=playback_mp4 is None or not playback_mp4.exists(), key="playback_analyze_btn"):
            if playback_mode.get("needs_qwen"):
                playback_lm_ok, playback_lm_msg = check_lm_studio_status()
                if not playback_lm_ok: st.error(f"Cannot run Mode {playback_mode_key}: LM Studio is not ready ({playback_lm_msg})."); st.stop()

            try:
                with st.spinner(f"Running Mode {playback_mode_key} on `{playback_mp4.name}`..."):
                    analytics.stats.reset()
                    playback_yolo_model = load_selected_yolo_model(yolo_model_choice)
                    playback_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    playback_matches_dir = settings.PLAYBACK_DIR / "matches" / f"mode{playback_mode_key}_{playback_timestamp}"
                    playback_matches_dir.mkdir(parents=True, exist_ok=True)

                    if playback_mode.get("needs_target"):
                        playback_context = cli._build_target_context([]) # DB mode
                        if not playback_context: raise RuntimeError("Could not build the target face context.")
                        playback_context["matches_dir"] = playback_matches_dir
                    elif playback_mode.get("needs_crop_dir"):
                        playback_context = {"matches_dir": playback_matches_dir}
                    else: playback_context = {}

                    playback_result = playback_mode["pipeline_fn"](str(playback_mp4), playback_yolo_model, **playback_context)

                playback_bucket, _ = playback_mode["classify_fn"](playback_result)
                st.session_state.playback_result = playback_result
                st.session_state.playback_result_mode = playback_mode_key
                playback_message = playback_result_message(playback_mode_key, playback_result)
                if playback_result_is_positive(playback_mode_key, playback_result): st.success(f"{playback_message}  \nBucket: `{playback_bucket}` · Evidence: `{playback_matches_dir}`")
                else: st.warning(f"{playback_message}  \nBucket: `{playback_bucket}` · Evidence: `{playback_matches_dir}`")
            except Exception as exc: st.error(f"AI analysis failed: {exc}")

        if st.session_state.get("playback_result") is not None and st.session_state.get("playback_result_mode") == playback_mode_key:
            st.info("Last result: " + playback_result_message(playback_mode_key, st.session_state.playback_result))