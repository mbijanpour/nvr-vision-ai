"""
================================================================================
Umbrella Security Solutions — Streamlit Visual Dashboard (app.py)
================================================================================
Runs alongside the existing terminal CLI (src/cli.py) without modifying it.
Launch with:
    streamlit run app.py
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
from datetime import datetime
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
from streamlit_autorefresh import st_autorefresh
from dotenv import load_dotenv

# =============================================================================
# PATH FIX & ENVIRONMENT SETUP
# =============================================================================
# 1. Ensure project root is on sys.path so 'src' and 'config' can be found
# (This is required because app.py is now inside the dashboard/ folder)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# 2. Load environment variables from .env file
load_dotenv()

# =============================================================================
# LOCAL IMPORTS (Now safe to load)
# =============================================================================
import config.settings as settings
from src import analytics, banner, logging_setup, pipeline, video, vlm
from src import cli
from src.detectors import person as person_detector

try:
    import torch
except ImportError:
    torch = None

def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception:
        return ""
    
# =============================================================================
# PAGE SETUP & CUSTOM STYLING
# =============================================================================

st.set_page_config(
    page_title="Umbrella Security Solutions — CCTV Pipeline",
    page_icon="☂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .umbrella-header {
        background: linear-gradient(90deg, #0f172a 0%, #1e293b 50%, #450a0a 100%);
        border-left: 5px solid #ef4444;
        padding: 1.1rem 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1.2rem;
    }
    .umbrella-title {
        color: #f8fafc;
        font-size: 1.6rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        margin: 0;
    }
    .umbrella-subtitle {
        color: #f87171;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.28em;
        margin-top: 0.25rem;
    }
    .delete-warning {
        background-color: #450a0a;
        border: 1px solid #ef4444;
        color: #fecaca;
        padding: 0.65rem 1rem;
        border-radius: 0.4rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
    }
    .safe-badge {
        background-color: #064e3b;
        border: 1px solid #10b981;
        color: #a7f3d0;
        padding: 0.65rem 1rem;
        border-radius: 0.4rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

MODE_DEFINITIONS = {
    "1": {
        "label": "Mode 1 — Person Detection (YOLO + Qwen VLM)",
        "short": "Person (YOLO + Qwen)",
        "needs_qwen": True,
        "needs_target": False,
        "frame_cfg_name": "FRAME_CONFIG_PERSON",
    },
    "2": {
        "label": "Mode 2 — Female Detection (YOLO + Qwen VLM)",
        "short": "Female (YOLO + Qwen)",
        "needs_qwen": True,
        "needs_target": False,
        "frame_cfg_name": "FRAME_CONFIG_GENDER",
    },
    "3": {
        "label": "Mode 3 — Male Detection (YOLO + Qwen VLM)",
        "short": "Male (YOLO + Qwen)",
        "needs_qwen": True,
        "needs_target": False,
        "frame_cfg_name": "FRAME_CONFIG_GENDER",
    },
    "4": {
        "label": "Mode 4 — Target Match (Face + Hair, Flag-Only)",
        "short": "Target Match (Face + Hair)",
        "needs_qwen": False,
        "needs_target": True,
        "frame_cfg_name": "FRAME_CONFIG_FACE",
    },
    "5": {
        "label": "Mode 5 — Person Detection (YOLO Only — Fast)",
        "short": "Person (YOLO Only)",
        "needs_qwen": False,
        "needs_target": False,
        "frame_cfg_name": "FRAME_CONFIG_PERSON",
    },
}


# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================

if "log_lines" not in st.session_state:
    st.session_state.log_lines = []
if "folder_path" not in st.session_state:
    try:
        last = cli._load_last_folder()
        st.session_state.folder_path = str(last) if last else ""
    except Exception:
        st.session_state.folder_path = ""
if "ref_folder_path" not in st.session_state:
    st.session_state.ref_folder_path = ""
if "selected_run_json_name" not in st.session_state:
    st.session_state.selected_run_json_name = None
if "run_crop_dirs" not in st.session_state:
    st.session_state.run_crop_dirs = {}
if "last_active_matches_dir" not in st.session_state:
    st.session_state.last_active_matches_dir = None
if "last_run_start_ts" not in st.session_state:
    st.session_state.last_run_start_ts = 0.0
if "loaded_yolo_name" not in st.session_state:
    st.session_state.loaded_yolo_name = settings.YOLO_MODEL_NAME


# =============================================================================
# HELPER FUNCTIONS & RUNTIME BRIDGES
# =============================================================================

def check_gpu_status() -> dict:
    # Try nvidia-smi first. It sees VRAM from ALL processes (LM Studio, YOLO, etc.)
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True
        )
        # Get the first GPU if multiple exist
        line = result.stdout.strip().split('\n')[0]
        name, used, total = [x.strip() for x in line.split(',')]
        return {
            "available": True,
            "name": name,
            "used_gb": float(used) / 1024.0,
            "total_gb": float(total) / 1024.0
        }
    except Exception:
        pass # Fall back to PyTorch if nvidia-smi fails

    if torch is not None and torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            used_gb = (total_b - free_b) / (1024 ** 3)
            total_gb = total_b / (1024 ** 3)
            return {"available": True, "name": name, "used_gb": used_gb, "total_gb": total_gb}
        except Exception:
            return {"available": True, "name": torch.cuda.get_device_name(0), "used_gb": 0.0, "total_gb": 0.0}
            
    return {"available": False, "name": "CPU Only", "used_gb": 0.0, "total_gb": 0.0}

def check_lm_studio_status() -> tuple[bool, str]:
    try:
        resp = requests.get(settings.LM_STUDIO_HEALTH_URL, timeout=2.5)
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("id", "") for m in data.get("data", [])]
        target = settings.LM_STUDIO_MODEL.lower()
        if any(target in m.lower() for m in models):
            return True, f"Online ({settings.LM_STUDIO_MODEL})"
        if models:
            return True, f"Online (Loaded: {', '.join(models)})"
        return False, "LM Studio server running, but no model is loaded."
    except Exception as exc:
        return False, f"Offline ({exc.__class__.__name__})"


def pick_folder_dialog(initial_dir: str = "", title: str = "Select Folder") -> str:
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        selected = filedialog.askdirectory(
            initialdir=initial_dir if initial_dir and os.path.isdir(initial_dir) else None,
            title=title,
        )
        root.destroy()
        return str(Path(selected)) if selected else ""
    except Exception as exc:
        st.warning(f"Could not open native folder dialog: {exc}")
        return ""


def resolve_yolo_model_path(yolo_model_name: str) -> Path:
    candidates = [
        settings.PROJECT_ROOT / yolo_model_name,
        settings.MODELS_DIR / yolo_model_name,
        settings.PROJECT_ROOT.parent / "models" / yolo_model_name,
    ]
    existing = next((p for p in candidates if p.exists()), None)
    if existing is not None:
        return existing
    if settings.MODELS_DIR.exists():
        return settings.MODELS_DIR / yolo_model_name
    return settings.PROJECT_ROOT / yolo_model_name


def load_selected_yolo_model(yolo_model_name: str):
    from ultralytics import YOLO
    resolved_path = resolve_yolo_model_path(yolo_model_name)
    for mod in (settings, cli, pipeline, person_detector):
        if hasattr(mod, "YOLO_MODEL_NAME"):
            setattr(mod, "YOLO_MODEL_NAME", yolo_model_name)
        if hasattr(mod, "MODEL_PATH"):
            setattr(mod, "MODEL_PATH", resolved_path)
    if st.session_state.loaded_yolo_name != yolo_model_name:
        for attr_name in ("_yolo_model", "yolo_model", "_model"):
            if hasattr(cli, attr_name):
                setattr(cli, attr_name, None)
        st.session_state.loaded_yolo_name = yolo_model_name
    if not resolved_path.exists():
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(resolved_path))
        if hasattr(cli, "_yolo_model"):
            setattr(cli, "_yolo_model", model)
        return model
    return cli._get_yolo_model()


def apply_runtime_settings(
    yolo_model_name: str, yolo_conf: float, delete_files: bool, frame_cfg_name: str, frame_cfg_values: dict,
    face_thresh: float, scale_relief: float, face_det_w: int, hair_enabled: bool, hair_tol: int,
    hair_match_thresh: float, hair_min_frames: int
):
    """
    Apply runtime overrides to config globals.

    NOTE: this function MUTATES shared config objects in place (both
    settings.FRAME_CONFIG_* dicts and settings.* scalars). This is
    required because downstream modules use `from config.settings import
    FRAME_CONFIG_X` and hold a reference to the original dict — replacing
    the global with a new dict would not be seen by those modules.

    The batch must therefore run on the same thread as the widget loop
    (currently true: Streamlit blocks the UI while _run_batch executes).
    If _run_batch is ever moved to a background thread, this contract must
    be revisited — mid-run slider changes would be visible to the pipeline.
    """
    target_dict = getattr(settings, frame_cfg_name, None)
    if isinstance(target_dict, dict):
        target_dict.update(frame_cfg_values)
    resolved_model_path = resolve_yolo_model_path(yolo_model_name)
    updates = {
        "YOLO_MODEL_NAME": yolo_model_name, "MODEL_PATH": resolved_model_path, "YOLO_CONF_THRESHOLD": float(yolo_conf),
        "DELETE_FILES": bool(delete_files), "FACE_MATCH_THRESHOLD": float(face_thresh), "SCALE_THRESHOLD_RELIEF": float(scale_relief),
        "FACE_DET_SIZE": (int(face_det_w), int(face_det_w)), "HAIR_LOG_ENABLED": bool(hair_enabled),
        "HAIR_HUE_TOLERANCE": int(hair_tol), "HAIR_MATCH_THRESHOLD": float(hair_match_thresh), "HAIR_MATCH_MIN_FRAMES": int(hair_min_frames),
    }
    from src import face, hair
    for mod in (settings, pipeline, person_detector, cli, face, hair, vlm):
        for k, v in updates.items():
            if hasattr(mod, k):
                setattr(mod, k, v)
    for var_name in ("DELETE_FILES", "_delete_mode", "delete_mode", "_delete_files"):
        if hasattr(cli, var_name):
            setattr(cli, var_name, bool(delete_files))


def resolve_cli_mode_arg(mode_key: str, fn) -> object:
    modes_dict = getattr(cli, "MODES", None)
    if isinstance(modes_dict, dict):
        try:
            src = inspect.getsource(fn)
            if "mode[" in src or "mode.get(" in src:
                if mode_key in modes_dict: return modes_dict[mode_key]
                if int(mode_key) in modes_dict: return modes_dict[int(mode_key)]
        except Exception:
            pass
        if mode_key not in modes_dict and int(mode_key) in modes_dict:
            return int(mode_key)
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
    if mode_key == "5": candidates.extend([settings.LOGS_DIR / "yolo_person_matches", settings.LOGS_DIR / "matches" / "yolo_person_matches", settings.LOGS_DIR / "person_matches"])
    elif mode_key == "1": candidates.extend([settings.LOGS_DIR / "person_matches", settings.LOGS_DIR / "matches" / "person_matches", settings.LOGS_DIR / "yolo_person_matches"])
    elif mode_key in ("2", "3"): candidates.extend([settings.LOGS_DIR / "gender_person_matches", settings.LOGS_DIR / "matches" / "gender_person_matches"])
    elif mode_key == "4": candidates.extend([settings.LOGS_DIR / "matches"])
    for c in candidates:
        if c.exists(): return c
    return candidates[0] if candidates else None


def get_mode_number(mode_str: str) -> str:
    """
    Extract just the mode number (e.g., '5') from any string.
    Handles old JSON files that stored the full label instead of just the number.
    """
    if not mode_str: return "N/A"
    s = str(mode_str).strip()
    if s in ("1", "2", "3", "4", "5"): return s
    
    # Try to find the number 1-5 in the string (e.g., "Mode 5 — ...")
    match = re.search(r'\b([1-5])\b', s)
    if match: return match.group(1)
    return s


def clear_directory_images(folder: Path | None):
    if folder is None or not folder.exists() or not folder.is_dir(): return
    try:
        for item in folder.iterdir():
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
                item.unlink(missing_ok=True)
    except Exception:
        pass


def collect_images_in_dir(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir(): return []
    images = []
    for item in folder.iterdir():
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS: images.append(item)
        elif item.is_dir():
            for sub in item.iterdir():
                if sub.is_file() and sub.suffix.lower() in IMAGE_EXTENSIONS: images.append(sub)
    return sorted(images, key=lambda p: p.stat().st_mtime, reverse=True)


def find_crops_for_run(run_data: dict, json_filename: str = "") -> list[Path]:
    candidate_dirs = []
    direct_files = []
    if json_filename and json_filename in st.session_state.run_crop_dirs:
        mapped = Path(st.session_state.run_crop_dirs[json_filename])
        if mapped.exists(): candidate_dirs.append(mapped)

    # Canonical crops block (modes 1, 4, 5 — both CLI and Streamlit writers).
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

    # Older schema: face_and_hair.matches_dir (CLI path, mode 4).
    fh_info = run_data.get("face_and_hair")
    if isinstance(fh_info, dict) and "matches_dir" in fh_info:
        v = fh_info.get("matches_dir")
        if isinstance(v, str) and v.strip():
            p = Path(v.strip())
            if not p.is_absolute(): p = settings.PROJECT_ROOT / p
            if p.exists() and p.is_dir(): candidate_dirs.append(p)

    if direct_files: return direct_files

    mode_str = str(run_data.get("mode", "")).lower()
    if "5" in mode_str or "yolo" in mode_str: candidate_dirs.extend([settings.LOGS_DIR / "yolo_person_matches", settings.LOGS_DIR / "matches" / "yolo_person_matches", settings.LOGS_DIR / "person_matches"])
    elif "1" in mode_str or "person" in mode_str: candidate_dirs.extend([settings.LOGS_DIR / "person_matches", settings.LOGS_DIR / "yolo_person_matches", settings.LOGS_DIR / "matches" / "person_matches"])
    elif "2" in mode_str or "3" in mode_str or "female" in mode_str or "male" in mode_str or "gender" in mode_str: candidate_dirs.extend([settings.LOGS_DIR / "gender_person_matches", settings.LOGS_DIR / "matches" / "gender_person_matches"])

    if settings.LOGS_DIR.exists():
        for d in sorted([p for p in settings.LOGS_DIR.iterdir() if p.is_dir() and p.name not in ("run_logs", "last_folder")], key=lambda p: p.stat().st_mtime, reverse=True):
            if d not in candidate_dirs: candidate_dirs.append(d)
    for folder in candidate_dirs:
        imgs = collect_images_in_dir(folder)
        if imgs: return imgs
    return []


def extract_box_and_conf(det) -> tuple[list | np.ndarray | None, float | None]:
    """
    Extract a (box, conf) pair from a detection.

    Accepts:
      - dict with one of "box"/"bbox"/"xyxy" and "conf"/"confidence"
      - numpy array of 4 (box) or 5 (box + conf) numbers
      - tuple/list of 2 where one element is a 4-element sequence
      - flat 4-element tuple/list of numbers (box only)
    """
    box, conf = None, None

    if isinstance(det, dict):
        # Avoid `det.get("box") or det.get("bbox")` — bool(np.ndarray)
        # raises ValueError for arrays with more than one element.
        for key in ("box", "bbox", "xyxy"):
            if key in det and det[key] is not None:
                box = det[key]
                break
        for key in ("conf", "confidence"):
            if key in det and det[key] is not None:
                conf = det[key]
                break

    elif isinstance(det, np.ndarray):
        arr = np.asarray(det).ravel()
        if arr.size == 4 and arr.dtype.kind in "fiub":
            box = arr
        elif arr.size == 5 and arr.dtype.kind in "fiub":
            box, conf = arr[:4], float(arr[4])

    elif isinstance(det, (tuple, list)) and len(det) >= 2:
        if hasattr(det[0], "__len__") and len(det[0]) == 4:
            box, conf = det[0], det[1]
        elif hasattr(det[1], "__len__") and len(det[1]) == 4:
            conf, box = det[0], det[1]
        elif len(det) == 4 and all(isinstance(x, (int, float, np.number)) for x in det):
            box = det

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


def list_run_jsons() -> list[Path]:
    if not settings.RUN_LOGS_DIR.exists(): return []
    return sorted(settings.RUN_LOGS_DIR.glob("run_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)


# =============================================================================
# HEADER BANNER
# =============================================================================

# Build the absolute path to the logo based on the new folder structure
logo_path = Path(__file__).resolve().parent.parent / "assets" / "logo.png"
logo_b64 = get_base64_image(logo_path)

if logo_b64:
    # If the image was found and encoded, create the img tag
    logo_html = f'<img src="data:image/png;base64,{logo_b64}" width="60" style="margin-right: 20px; border-radius: 8px; object-fit: contain;">'
else:
    # If the image is missing, fall back to nothing (no broken image icon)
    logo_html = ""

st.markdown(
    f"""
    <div class="umbrella-header" style="display: flex; align-items: center;">
        {logo_html}
        <div>
            <div class="umbrella-title">NVR VISION AI</div>
            <div class="umbrella-subtitle">C C T V &nbsp; V I D E O &nbsp; A N A L Y S I S &nbsp; D A S H B O A R D</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# SIDEBAR: MODE & DYNAMIC CONFIGURATION
# =============================================================================

with st.sidebar:
    st.header("⚙️ Pipeline Control")

    selected_mode_key = st.selectbox(
        "Operation Mode",
        options=list(MODE_DEFINITIONS.keys()),
        format_func=lambda k: MODE_DEFINITIONS[k]["label"],
        index=4,
    )
    active_mode_meta = MODE_DEFINITIONS[selected_mode_key]
    st.divider()

    st.subheader("🖥️ Hardware & Services")
    
    # Add a manual refresh button right above the GPU stats
    if st.button("🔄 Refresh Hardware Stats", use_container_width=True):
        st.rerun()

    gpu_info = check_gpu_status()
    if gpu_info["available"]:
        st.success(f"**GPU Active:** {gpu_info['name']}\n\nVRAM Used: `{gpu_info['used_gb']:.2f} / {gpu_info['total_gb']:.1f} GB`")
    else:
        st.warning("**GPU:** Not detected (Running on CPU)")

    st.divider()
    st.subheader("🛡️ Safety & Gallery Behavior")
    delete_files_toggle = st.toggle("Delete Flagged Videos (DELETE_FILES)", value=bool(settings.DELETE_FILES))
    clear_gallery_on_run = st.toggle("Clear Previous Snapshots on New Run", value=True)

    if delete_files_toggle and selected_mode_key != "4":
        st.markdown('<div class="delete-warning">⚠️ LIVE DELETE ACTIVE: Videos without the target will be permanently deleted!</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="safe-badge">🔒 SAFE MODE (Dry-Run): No video files will be deleted.</div>', unsafe_allow_html=True)

    st.divider()
    st.subheader("🎯 Stage 1: YOLO Pre-Filter")
    yolo_options = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]
    current_yolo_idx = yolo_options.index(settings.YOLO_MODEL_NAME) if settings.YOLO_MODEL_NAME in yolo_options else 0
    yolo_model_choice = st.selectbox("YOLO Weights File", options=yolo_options, index=current_yolo_idx)
    yolo_conf_slider = st.slider("YOLO Confidence Threshold", 0.15, 0.90, float(settings.YOLO_CONF_THRESHOLD), 0.05)

    st.subheader(f"🎞️ Frame Sampling ({active_mode_meta['short']})")
    active_frame_cfg = getattr(settings, active_mode_meta["frame_cfg_name"])
    cfg_interval = st.number_input("Interval Between Frames (sec)", 1, 30, int(active_frame_cfg["interval_seconds"]))
    col_min, col_max = st.columns(2)
    with col_min: cfg_min_frames = st.number_input("Min Frames", 1, 50, int(active_frame_cfg["min_frames"]))
    with col_max: cfg_max_frames = st.number_input("Max Frames", 2, 120, int(active_frame_cfg["max_frames"]))

    st.markdown("**📷 Snapshot & Frame Resolution**")
    res_mode = st.radio("Resolution Control Mode", ["Preset Widths", "Custom Pixel Slider"], horizontal=True, label_visibility="collapsed")
    curr_width = int(active_frame_cfg["width"])
    if res_mode == "Preset Widths":
        preset_map = {384: "384 px", 512: "512 px", 768: "768 px", 1024: "1024 px", 1280: "1280 px", 1920: "1920 px", 2560: "2560 px"}
        if curr_width not in preset_map: preset_map[curr_width] = f"{curr_width} px"
        sorted_widths = sorted(preset_map.keys())
        cfg_width = st.selectbox("Sampled Frame Width (px)", sorted_widths, sorted_widths.index(curr_width), format_func=lambda w: preset_map[w])
    else:
        cfg_width = st.slider("Custom Sampled Frame Width (px)", 320, 2560, min(max(curr_width, 320), 2560), 64)

    snapshot_jpeg_quality = st.slider("Saved Snapshot Crop Quality (%)", 50, 100, 95, 5)

    face_thresh_val, scale_relief_val, face_det_w_val, hair_enabled_val, hair_tol_val, hair_match_thresh_val, hair_min_frames_val = (
        float(settings.FACE_MATCH_THRESHOLD), float(settings.SCALE_THRESHOLD_RELIEF), int(settings.FACE_DET_SIZE[0]),
        bool(settings.HAIR_LOG_ENABLED), int(settings.HAIR_HUE_TOLERANCE), float(settings.HAIR_MATCH_THRESHOLD), int(settings.HAIR_MATCH_MIN_FRAMES)
    )

    if selected_mode_key == "4":
        st.divider()
        st.subheader("🧑 Face & Hair Recognition")
        face_thresh_val = st.slider("Base Face Match Threshold", 0.25, 0.80, float(settings.FACE_MATCH_THRESHOLD), 0.05)
        scale_relief_val = st.slider("Small-Face Threshold Relief", 0.00, 0.25, float(settings.SCALE_THRESHOLD_RELIEF), 0.01)
        face_det_w_val = st.selectbox("SCRFD Detection Size", [640, 1024, 1280], index=[640, 1024, 1280].index(int(settings.FACE_DET_SIZE[0])) if int(settings.FACE_DET_SIZE[0]) in [640, 1024, 1280] else 1)
        hair_enabled_val = st.checkbox("Enable Hair Logging", value=bool(settings.HAIR_LOG_ENABLED))
        if hair_enabled_val:
            hair_tol_val = st.slider("Hair Hue Tolerance (°)", 5, 60, int(settings.HAIR_HUE_TOLERANCE))
            # Allow up to 1.5 so the user can re-enable or further disable the tier.
            hair_match_thresh_val = st.slider("Hair Match Threshold (>1.0 disables flagging)", 0.50, 1.50, float(settings.HAIR_MATCH_THRESHOLD), 0.01)
            hair_min_frames_val = st.number_input("Hair Min Matching Frames", 1, 10, int(settings.HAIR_MATCH_MIN_FRAMES))

    apply_runtime_settings(
        yolo_model_choice, yolo_conf_slider, delete_files_toggle, active_mode_meta["frame_cfg_name"],
        {"interval_seconds": int(cfg_interval), "min_frames": int(cfg_min_frames), "max_frames": int(cfg_max_frames), "width": int(cfg_width)},
        face_thresh_val, scale_relief_val, face_det_w_val, hair_enabled_val, hair_tol_val, hair_match_thresh_val, hair_min_frames_val,
    )


# =============================================================================
# LIVE RTSP PROCESSOR (For Live Dashboard Tab)
# =============================================================================
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp" # Force TCP for stability

class RTSPYoloProcessor(VideoProcessorBase):
    def __init__(self, rtsp_url, model):
        self.rtsp_url = rtsp_url
        self.model = model
        self.latest_frame = None
        self.running = True
        self.status = "Connecting to NVR..."
        self.cap = None
        
        self.thread = threading.Thread(target=self._update_frame, daemon=True)
        self.thread.start()

    def _update_frame(self):
        try:
            self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            if not self.cap.isOpened():
                self.status = "Failed to open RTSP stream."
                return

            self.status = "Live"
            while self.running:
                ret, frame = self.cap.read()
                if ret:
                    self.latest_frame = frame
                else:
                    self.status = "Stream disconnected."
                    time.sleep(0.1)
        except Exception as e:
            self.status = f"Error: {e}"

    def recv(self, frame):
        # Ignore the webcam frame entirely
        if self.latest_frame is None:
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(img, self.status, (50, 240), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        img = self.latest_frame.copy()

        # Run YOLO
        results = self.model(img, conf=settings.YOLO_CONF_THRESHOLD, verbose=False)[0]
        
        for box in results.boxes:
            if int(box.cls[0]) == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"Person {conf:.2f}", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                            
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# =============================================================================
# MAIN WORKSPACE TABS
# =============================================================================

tab_run, tab_live, tab_alerts, tab_results, tab_history, tab_inspector = st.tabs(
    ["🚀 Run Batch Pipeline", "📡 Live NVR Feed", "🚨 Live AI Alerts", "🖼️ Results & Crop Gallery", "📊 Historical Runs", "🔍 Single-Video Inspector"]
)

# -----------------------------------------------------------------------------
# TAB 1: RUN PIPELINE
# -----------------------------------------------------------------------------
with tab_run:
    st.subheader(f"Active Mode: {active_mode_meta['label']}")
    col_path, col_browse = st.columns([5, 1])
    with col_browse:
        st.write("")
        st.write("")
        if st.button("📂 Browse Folder...", key="btn_browse_cctv", use_container_width=True):
            picked = pick_folder_dialog(st.session_state.folder_path, "Select CCTV Video Folder")
            if picked:
                st.session_state.folder_path = picked
                st.rerun()
    with col_path:
        folder_input = st.text_input("CCTV Video Folder Path", value=st.session_state.folder_path, placeholder=r"D:\CCTV_Footage\Camera_01")
        st.session_state.folder_path = folder_input.strip().strip('"').strip("'")

    folder_path_obj = Path(st.session_state.folder_path) if st.session_state.folder_path else None
    discovered_videos = []
    if folder_path_obj and folder_path_obj.is_dir():
        try:
            discovered_videos = pipeline.find_videos(folder_path_obj)
            st.info(f"✅ Found **{len(discovered_videos)}** supported video(s) in `{folder_path_obj}` · Sampling at **{cfg_width}px** width every **{cfg_interval}s**")
        except Exception as exc:
            st.error(f"Error scanning folder: {exc}")

    target_photo_paths: list[Path] = []
    if selected_mode_key == "4":
        st.markdown("#### 🎯 Target Reference Photos")
        ref_col1, ref_col2 = st.columns(2)
        with ref_col1:
            uploaded_refs = st.file_uploader("Option A: Drag & drop reference photos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
        with ref_col2:
            r_input_col, r_btn_col = st.columns([3, 1])
            with r_btn_col:
                st.write("")
                st.write("")
                if st.button("📂 Browse...", key="btn_browse_ref_folder", use_container_width=True):
                    picked_ref = pick_folder_dialog(st.session_state.ref_folder_path, "Select Target Reference Photos Folder")
                    if picked_ref:
                        st.session_state.ref_folder_path = picked_ref
                        st.rerun()
            with r_input_col:
                ref_folder_or_files = st.text_input("Option B: Local folder or photo path", value=st.session_state.ref_folder_path)
                st.session_state.ref_folder_path = ref_folder_or_files.strip().strip('"').strip("'")

        if uploaded_refs:
            temp_ref_dir = Path(tempfile.gettempdir()) / "umbrella_ui_refs"
            temp_ref_dir.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_refs:
                dest = temp_ref_dir / uf.name
                dest.write_bytes(uf.getvalue())
                target_photo_paths.append(dest)

        if st.session_state.ref_folder_path:
            raw_ref = Path(st.session_state.ref_folder_path)
            if raw_ref.is_file() and raw_ref.suffix.lower() in IMAGE_EXTENSIONS: target_photo_paths.append(raw_ref)
            elif raw_ref.is_dir():
                for item in sorted(raw_ref.iterdir()):
                    if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS: target_photo_paths.append(item)

        target_photo_paths = list(dict.fromkeys(target_photo_paths))
        if target_photo_paths:
            st.caption(f"✅ Loaded **{len(target_photo_paths)}** reference photo(s):")
            thumb_cols = st.columns(min(len(target_photo_paths), 6))
            for idx, p in enumerate(target_photo_paths[:6]):
                with thumb_cols[idx]: st.image(str(p), caption=p.name, width=110)

    # UI Buttons
    start_disabled = not (folder_path_obj and folder_path_obj.is_dir() and discovered_videos)
    if selected_mode_key == "4" and not target_photo_paths: start_disabled = True

    col_btn_start, col_btn_stop = st.columns(2)
    with col_btn_start:
        start_btn = st.button("▶️ Start Batch Processing", type="primary", disabled=start_disabled, use_container_width=True)
    with col_btn_stop:
        stop_btn = st.button("🛑 Stop Batch", type="secondary", use_container_width=True, help="Safely interrupt an active run and save partial JSON/Log data.")

    progress_bar = st.progress(0.0, text="Idle — Ready to start.")
    kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
    kpi_videos, kpi_frames, kpi_yolo, kpi_stage2 = kpi_c1.empty(), kpi_c2.empty(), kpi_c3.empty(), kpi_c4.empty()

    live_col_img, live_col_log = st.columns([1, 1])
    with live_col_img:
        st.markdown("**👁️ Live Frame Inspection**")
        live_frame_box = st.empty()
        live_frame_box.info("Frames analyzed by YOLO will appear here in real time.")
        status_msg_box = st.empty()
    with live_col_log:
        st.markdown("**📜 Live Pipeline Console & Logs**")
        live_log_box = st.empty()

    def refresh_kpis(total_vids: int):
        done, frames, y_frames = analytics.stats.videos_processed, analytics.stats.frames_extracted, analytics.stats.yolo_frames
        y_avg = (analytics.stats.yolo_time / y_frames * 1000) if y_frames > 0 else 0.0
        kpi_videos.metric("Videos Processed", f"{done} / {total_vids}")
        kpi_frames.metric("Frames Extracted", f"{frames}")
        kpi_yolo.metric("YOLO Avg Speed", f"{y_avg:.1f} ms/frame")
        if selected_mode_key == "4": kpi_stage2.metric("Faces / Matches", f"{analytics.stats.faces_detected} / {analytics.stats.matches_found}")
        elif active_mode_meta["needs_qwen"]:
            q_frames = analytics.stats.qwen_frames
            kpi_stage2.metric("Qwen VLM Calls", f"{q_frames} ({((analytics.stats.qwen_time / q_frames) if q_frames > 0 else 0.0):.2f}s avg)")
        else: kpi_stage2.metric("Mode", f"YOLO-Only ({yolo_model_choice})")

    refresh_kpis(len(discovered_videos))

    if start_btn:
        if active_mode_meta["needs_qwen"]:
            lm_ok, lm_msg = check_lm_studio_status()
            if not lm_ok:
                st.error(f"Cannot start: LM Studio is not ready ({lm_msg}). Please start the local server.")
                st.stop()

        st.session_state.log_lines = []
        start_ts = time.time()
        start_dt = datetime.fromtimestamp(start_ts)
        st.session_state.last_run_start_ts = start_ts
        analytics.stats.reset()
        cli._save_last_folder(folder_path_obj)
        total_vids = len(discovered_videos)
        buckets = {}

        # Log & JSON file naming
        timestamp_str = start_dt.strftime('%Y%m%d_%H%M%S')
        json_filename = f"run_{timestamp_str}.json"
        log_filename = f"run_{timestamp_str}.log"
        settings.RUN_LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_path = settings.RUN_LOGS_DIR / log_filename
        json_path = settings.RUN_LOGS_DIR / json_filename

        with open(log_path, "w", encoding="utf-8") as lf:
            lf.write(f"=== UMBRELLA PIPELINE RUN STARTED: {start_dt.isoformat()} ===\n")

        orig_cprint, orig_yolo_detect, orig_save_person_crop = banner.cprint, person_detector.yolo_detect_person, getattr(pipeline, "_save_person_crop", None)
        gender_matches_dir = settings.LOGS_DIR / "gender_person_matches"
        gender_crop_counter = {"count": 0}

        def ui_cprint(text, color="", bold=False):
            orig_cprint(text, color=color, bold=bold)
            clean = ANSI_ESCAPE_RE.sub("", str(text))
            st.session_state.log_lines.append(clean)
            live_log_box.code("\n".join(st.session_state.log_lines[-32:]) or "Starting...", language="text")
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(clean + "\n")
            done = min(analytics.stats.videos_processed, total_vids)
            progress_bar.progress(min((done / total_vids) if total_vids > 0 else 0.0, 1.0), text=f"Processing batch: {done}/{total_vids} videos completed...")
            refresh_kpis(total_vids)

        def ui_save_person_crop(pil_image, box, matches_dir, video_stem, frame_idx, conf):
            if matches_dir is None: return None
            try:
                matches_path = Path(matches_dir)
                matches_path.mkdir(parents=True, exist_ok=True)
                frame_rgb = np.array(pil_image.convert("RGB"))
                crop_rgb = pipeline._crop_person(frame_rgb, np.asarray(box))
                if crop_rgb.size == 0: return None
                conf_val = float(conf) if conf is not None else 0.0
                out_path = matches_path / f"{video_stem}_f{int(frame_idx):02d}_{conf_val:.2f}.jpg"
                Image.fromarray(crop_rgb).save(str(out_path), format="JPEG", quality=int(snapshot_jpeg_quality))
                return out_path
            except Exception:
                if orig_save_person_crop is not None:
                    return orig_save_person_crop(pil_image, box, matches_dir, video_stem, frame_idx, conf)
                return None

        def ui_yolo_detect(pil_image, model):
            # yolo_detect_person returns (person_found, conf, elapsed, best_box).
            # Unpack so we can (a) build a box list for drawing and
            # (b) report an accurate detection count.
            person_found, conf, elapsed, best_box = orig_yolo_detect(pil_image, model)
            try:
                dets_for_draw = []
                if person_found and best_box is not None:
                    dets_for_draw.append({"box": best_box, "conf": float(conf)})
                annotated = draw_yolo_boxes(pil_image, dets_for_draw)
                n_dets = len(dets_for_draw)
                live_frame_box.image(
                    annotated,
                    caption=f"Frame #{analytics.stats.yolo_frames} ({pil_image.width}x{pil_image.height}px) | Detections: {n_dets}",
                    use_container_width=True,
                )
                if selected_mode_key in ("2", "3") and dets_for_draw:
                    gender_matches_dir.mkdir(parents=True, exist_ok=True)
                    box, box_conf = extract_box_and_conf(dets_for_draw[0])
                    if box is not None:
                        gender_crop_counter["count"] += 1
                        ui_save_person_crop(pil_image, box, gender_matches_dir, f"mode{selected_mode_key}_vid{analytics.stats.videos_processed + 1}", gender_crop_counter["count"], box_conf or 0.0)
            except Exception:
                pass
            refresh_kpis(total_vids)
            return (person_found, conf, elapsed, best_box)

        banner.cprint = cli.cprint = pipeline.cprint = vlm.cprint = analytics.cprint = ui_cprint
        person_detector.yolo_detect_person = pipeline.yolo_detect_person = ui_yolo_detect
        if orig_save_person_crop is not None: pipeline._save_person_crop = ui_save_person_crop

        status_msg_box.info(f"Loading {yolo_model_choice} and executing Mode {selected_mode_key} batch...")

        run_finished = False
        active_matches_dir = None
        try:
            yolo_model = load_selected_yolo_model(yolo_model_choice)
            status_msg_box.empty()

            # -----------------------------------------------------------------
            # Mode 4 uses `yolo_model()` directly in pipeline.py instead of
            # `yolo_detect_person()`. We proxy the model so we can still
            # draw the live frame inspection for Mode 4.
            # -----------------------------------------------------------------
            if selected_mode_key == "4":
                class Mode4YoloProxy:
                    def __init__(self, real_model):
                        self.real_model = real_model
                    
                    def __call__(self, *args, **kwargs):
                        results = self.real_model(*args, **kwargs)
                        try:
                            pil_image = args[0] if args else kwargs.get("source")
                            if pil_image is not None and hasattr(pil_image, "width"):
                                res = results[0]
                                dets_for_draw = []
                                if res.boxes is not None and len(res.boxes) > 0:
                                    xyxy = res.boxes.xyxy.cpu().numpy()
                                    classes = res.boxes.cls.cpu().numpy()
                                    confs = res.boxes.conf.cpu().numpy()
                                    for i in range(len(xyxy)):
                                        if int(classes[i]) == 0: # Person class
                                            dets_for_draw.append({"box": xyxy[i], "conf": float(confs[i])})
                                
                                annotated = draw_yolo_boxes(pil_image, dets_for_draw)
                                n_dets = len(dets_for_draw)
                                live_frame_box.image(
                                    annotated,
                                    caption=f"Frame #{analytics.stats.yolo_frames + 1} ({pil_image.width}x{pil_image.height}px) | Detections: {n_dets}",
                                    use_container_width=True,
                                )
                        except Exception:
                            pass
                        refresh_kpis(total_vids)
                        return results
                    
                    def __getattr__(self, name):
                        return getattr(self.real_model, name)

                yolo_model = Mode4YoloProxy(yolo_model)

            # Build per-mode context. Modes 2 and 3 need no context at all
            # (their pipeline functions accept only video_path and yolo_model).
            context = None
            if selected_mode_key == "4":
                context = cli._build_target_context(target_photo_paths)
                if not context:
                    st.error("Failed to build target context — no reference face detected.")
            elif selected_mode_key in ("1", "5"):
                mode_arg_crop = resolve_cli_mode_arg(selected_mode_key, cli._build_crop_context)
                context = cli._build_crop_context(mode_arg_crop)
            else:
                context = {}

            if context is not None:
                active_matches_dir = extract_matches_dir_from_context(context, selected_mode_key)

                if clear_gallery_on_run:
                    clear_directory_images(active_matches_dir)
                    if selected_mode_key == "5":
                        clear_directory_images(settings.LOGS_DIR / "yolo_person_matches")
                        clear_directory_images(settings.LOGS_DIR / "matches" / "yolo_person_matches")
                    elif selected_mode_key == "1":
                        clear_directory_images(settings.LOGS_DIR / "person_matches")
                        clear_directory_images(settings.LOGS_DIR / "matches" / "person_matches")
                    elif selected_mode_key in ("2", "3"):
                        clear_directory_images(gender_matches_dir)

                mode_arg_batch = resolve_cli_mode_arg(selected_mode_key, cli._run_batch)
                buckets = cli._run_batch(folder_path_obj, yolo_model, mode_arg_batch, context)
                if buckets is None: buckets = {}
                run_finished = True

        except Exception as e:
            # Real error (not st.stop() / not Ctrl+C). Log and surface.
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(f"\n[SYSTEM] Run failed: {type(e).__name__}: {e}\n")
            st.error(f"Run failed: {type(e).__name__}: {e}")
        finally:
            end_ts = time.time()

            # Build summary using the canonical schema (same shape as
            # src.cli._run_batch's summary). Keeps the two producers in
            # sync so Historical Runs and Results tabs can read either.
            run_payload = {
                "started_at": start_dt.isoformat(),
                "ended_at": datetime.fromtimestamp(end_ts).isoformat(),
                "mode": active_mode_meta["label"],
                "folder": str(folder_path_obj),
                "delete_mode": bool(settings.DELETE_FILES) if not active_mode_meta["needs_target"] else False,
                "qwen_model": settings.LM_STUDIO_MODEL if active_mode_meta["needs_qwen"] else None,
                "yolo_model": yolo_model_choice,
                "frame_config": getattr(settings, active_mode_meta["frame_cfg_name"], {}),
                "total_videos": total_vids,
                "buckets": buckets,
                "wall_clock_seconds": end_ts - start_ts,
                "yolo": {
                    "frames": analytics.stats.yolo_frames,
                    "seconds": analytics.stats.yolo_time,
                },
            }
            if analytics.stats.qwen_frames > 0:
                run_payload["qwen"] = {
                    "frames": analytics.stats.qwen_frames,
                    "seconds": analytics.stats.qwen_time,
                    "prompt_tokens": analytics.stats.qwen_prompt_tokens,
                    "completion_tokens": analytics.stats.qwen_completion_tokens,
                    "total_tokens": analytics.stats.qwen_total_tokens,
                }
            if active_mode_meta["needs_target"]:
                run_payload["face_and_hair"] = {
                    "faces_detected": analytics.stats.faces_detected,
                    "face_matches_found": analytics.stats.matches_found,
                    "hair_matches_found": analytics.stats.hair_matches_found,
                    "matches_dir": str(active_matches_dir) if active_matches_dir else "",
                }
            if active_matches_dir is not None:
                run_payload["crops"] = {"matches_dir": str(active_matches_dir)}

            json_path.write_text(json.dumps(run_payload, indent=4), encoding="utf-8")
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(f"=== RUN ENDED AT {datetime.fromtimestamp(end_ts).isoformat()} ===\n")

            st.session_state.selected_run_json_name = json_filename
            if active_matches_dir is not None:
                st.session_state.run_crop_dirs[json_filename] = str(active_matches_dir)

            banner.cprint = cli.cprint = pipeline.cprint = vlm.cprint = analytics.cprint = orig_cprint
            person_detector.yolo_detect_person = pipeline.yolo_detect_person = orig_yolo_detect
            if orig_save_person_crop is not None: pipeline._save_person_crop = orig_save_person_crop

            progress_bar.progress(1.0, text=f"Pipeline sequence finalized.")
            if run_finished:
                st.success("✅ Sequence finished! The **Results & Crop Gallery** tab has been automatically refreshed.")


# -----------------------------------------------------------------------------
# TAB 1.5: LIVE NVR FEED
# -----------------------------------------------------------------------------
with tab_live:
    st.subheader("📡 Live NVR Camera Stream")
    st.info("This streams live video from your NVR and runs YOLO in real-time.")
    
    col_nvr, col_ch, col_btn = st.columns([2, 1, 1])
    
    with col_nvr:
        nvr_choice = st.selectbox("Select NVR", ["NVR 1 (5-Series)", "NVR 2 (4-Series)"])
    with col_ch:
        # Allows selecting any channel from 1 to 32
        ch_num = st.number_input("Channel (1-32)", min_value=1, max_value=32, value=1)
    with col_btn:
        st.write("")
        st.write("")
        start_live = st.checkbox("🟢 Start Live Stream", value=False)
        
    if start_live:
        # Get credentials based on the selected NVR
        if "1" in nvr_choice:
            ip = os.getenv("NVR1_IP", "192.168.1.110")
            user = os.getenv("NVR1_USER", "admin")
            # Replace '@' with '%40' for the URL
            pwd = os.getenv("NVR1_PASS", "").replace("@", "%40")
        else:
            ip = os.getenv("NVR2_IP", "192.168.1.111")
            user = os.getenv("NVR2_USER", "admin")
            pwd = os.getenv("NVR2_PASS", "").replace("@", "%40")
            
        # Dynamically build the RTSP URL based on the dropdowns
        active_url = f"rtsp://{user}:{pwd}@{ip}:554/cam/realmonitor?channel={ch_num}&subtype=1"
        
        st.warning(f"⏳ Connecting to {nvr_choice}, Channel {ch_num}...")
        
        yolo_live_model = load_selected_yolo_model(yolo_model_choice)
        
        webrtc_streamer(
            key=f"live-nvr-feed-{ip}-{ch_num}", # Key must be unique per channel!
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: RTSPYoloProcessor(active_url, yolo_live_model),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
    else:
        st.info("Check the box above to start the live feed.")

# -----------------------------------------------------------------------------
# TAB 1.75: LIVE AI ALERTS & BACKGROUND CONTROL
# -----------------------------------------------------------------------------
with tab_alerts:
    st.subheader("🚨 Background Motion AI Alerts")
    
    # --- SESSION STATE FOR PROCESS MANAGEMENT ---
    if "bg_process" not in st.session_state:
        st.session_state.bg_process = None
        
    bg_log_path = settings.LOGS_DIR / "alerts" / "background_ai_console.log"
    settings.LOGS_DIR.joinpath("alerts").mkdir(parents=True, exist_ok=True)

    # --- CONTROL BUTTONS ---
    col_start, col_stop, col_refresh = st.columns(3)
    
    with col_start:
        start_disabled = st.session_state.bg_process is not None and st.session_state.bg_process.poll() is None
        if st.button("▶️ Start Background AI", type="primary", disabled=start_disabled, use_container_width=True):
            with open(bg_log_path, "w", encoding="utf-8") as f:
                f.write("=== STARTING BACKGROUND AI SERVICE ===\n")
                
            st.session_state.bg_process = subprocess.Popen(
                [sys.executable, "-u", "services/background_ai.py"],
                stdout=open(bg_log_path, "a", encoding="utf-8"),
                stderr=subprocess.STDOUT,
                cwd=os.getcwd()
            )
            st.success("Background AI Started!")
            time.sleep(1)
            st.rerun()

    with col_stop:
        stop_disabled = st.session_state.bg_process is None or st.session_state.bg_process.poll() is not None
        if st.button("🛑 Stop Background AI", type="secondary", disabled=stop_disabled, use_container_width=True):
            if st.session_state.bg_process:
                st.session_state.bg_process.terminate()
                st.session_state.bg_process = None
                with open(bg_log_path, "a", encoding="utf-8") as f:
                    f.write("\n=== BACKGROUND AI STOPPED BY USER ===\n")
            st.warning("Background AI Stopped.")
            time.sleep(1)
            st.rerun()

    with col_refresh:
        if st.button("🔄 Refresh Manually", use_container_width=True):
            st.rerun()

    # Show status
    is_running = st.session_state.bg_process is not None and st.session_state.bg_process.poll() is None
    
    if is_running:
        st.markdown("<div class='safe-badge'>🟢 Background AI is currently RUNNING</div>", unsafe_allow_html=True)
        st_autorefresh(interval=2000, limit=None, key="bg_ai_refresh")
    else:
        st.markdown("<div class='delete-warning'>🔴 Background AI is STOPPED</div>", unsafe_allow_html=True)

    st.divider()

    # --- LIVE CONSOLE & ALERTS SPLIT ---
    # THIS WAS THE MISSING LINE!
    col_console, col_gallery = st.columns([1, 1])

    with col_console:
        st.markdown("#### 📜 Live AI Console")
        if bg_log_path.exists():
            with open(bg_log_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                clean_lines = [ANSI_ESCAPE_RE.sub("", line) for line in lines[-50:]]
                log_text = "".join(clean_lines)
                st.code(log_text if log_text else "Waiting for output...", language="text")
        else:
            st.info("Console will appear here once you start the AI.")

    with col_gallery:
        # --- NEW TOGGLE ---
        view_mode = st.radio(
            "View Mode", 
            ["🖼️ Latest Alerts", "📸 Live Frame Inspection"], 
            horizontal=True
        )
        
        if view_mode == "📸 Live Frame Inspection":
            st.markdown("#### Live AI View")
            st.caption("This shows the most recent frame the AI processed, complete with YOLO bounding boxes.")
            latest_frame_path = settings.LOGS_DIR / "alerts" / "latest_inspection.jpg"
            
            if latest_frame_path.exists():
                # Display the live frame
                st.image(str(latest_frame_path), use_container_width=True)
            else:
                st.info("Waiting for the next motion event to generate a frame...")
                
        else:
            st.markdown("#### 🖼️ Latest Alerts")
            alerts_dir = settings.LOGS_DIR / "alerts"
            alert_files = sorted(alerts_dir.glob("*.jpg"), key=os.path.getmtime, reverse=True) if alerts_dir.exists() else []
            
            if not alert_files:
                st.info("No alerts saved yet.")
            else:
                st.metric("Total Alerts Saved", len(alert_files))
                
                # --- PAGINATION LOGIC ---
                items_per_page = 10
                total_pages = (len(alert_files) + items_per_page - 1) // items_per_page
                
                if total_pages > 1:
                    page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
                else:
                    page = 1
                    
                start_idx = (page - 1) * items_per_page
                end_idx = start_idx + items_per_page
                display_files = alert_files[start_idx:end_idx]
                
                st.caption(f"Showing {start_idx + 1}–{min(end_idx, len(alert_files))} of {len(alert_files)} alerts")
                
                grid_cols = st.columns(2)
                for idx, filepath in enumerate(display_files):
                    with grid_cols[idx % 2]:
                        st.image(str(filepath), caption=filepath.name, use_container_width=True)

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
            st.write("")
            st.write("")
            if st.button("🔄 Refresh Latest", use_container_width=True):
                st.session_state.selected_run_json_name = run_jsons[0].name
                st.rerun()
        with top_sel_col:
            chosen_json_name = st.selectbox("Select Run Summary to Inspect", options=json_names, index=default_idx, format_func=lambda n: f"{n} ({datetime.fromtimestamp((settings.RUN_LOGS_DIR / n).stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')})")
            st.session_state.selected_run_json_name = chosen_json_name

        selected_json_path = settings.RUN_LOGS_DIR / chosen_json_name
        run_data = json.loads(selected_json_path.read_text(encoding="utf-8"))

        m1, m2, m3, m4 = st.columns(4)
        mode_val = get_mode_number(run_data.get("mode", "N/A"))
        m1.metric("Mode", f"Mode {mode_val}" if mode_val != "N/A" else "N/A")
        m2.metric("Total Videos", run_data.get("total_videos", 0))
        m3.metric("Wall Clock Time", f"{run_data.get('wall_clock_seconds', 0):.1f}s")
        m4.metric("Delete Mode", "LIVE DELETE" if run_data.get("delete_mode") else "Safe Dry-Run")

        # Extended Metrics for YOLO & LM Studio performance
        st.markdown("##### ⏱️ AI Performance Summary")
        pm1, pm2, pm3, pm4 = st.columns(4)
        yolo_data, qwen_data = run_data.get("yolo", {}) or {}, run_data.get("qwen", {}) or {}
        # Canonical keys: frames/seconds. Fall back for older JSON files.
        y_seconds = yolo_data.get("seconds", yolo_data.get("total_seconds", 0.0))
        y_frames = yolo_data.get("frames", yolo_data.get("frames_analyzed", 0))
        q_seconds = qwen_data.get("seconds", qwen_data.get("total_seconds", 0.0))
        q_frames = qwen_data.get("frames", qwen_data.get("frames_analyzed", 0))
        pm1.metric("YOLO Time", f"{float(y_seconds):.1f}s")
        pm2.metric("YOLO Frames", int(y_frames))
        pm3.metric("LM Studio Time", f"{float(q_seconds):.1f}s")
        pm4.metric("LM Studio Tokens", int(qwen_data.get("total_tokens", 0)))

        buckets = run_data.get("buckets", {})
        if isinstance(buckets, dict) and buckets:
            st.markdown("#### 📂 Classification Buckets")
            b_cols = st.columns(len(buckets))
            for idx, (b_name, b_items) in enumerate(buckets.items()):
                b_cols[idx].metric(b_name.replace("_", " ").title(), len(b_items) if isinstance(b_items, list) else int(b_items))
            for b_name, b_items in buckets.items():
                if isinstance(b_items, list) and b_items:
                    with st.expander(f"📋 {b_name.replace('_', ' ').title()} ({len(b_items)} videos)", expanded=False):
                        st.code("\n".join(str(Path(run_data.get("folder", "")) / item) if not Path(str(item)).is_absolute() else str(item) for item in b_items), language="text")

        st.divider()
        st.markdown("#### 🖼️ Saved Person & Face Match Snapshots")
        crop_files = find_crops_for_run(run_data, json_filename=chosen_json_name)

        if not crop_files:
            st.info("No saved snapshots found for this run.")
        else:
            filter_col, grid_col, limit_col = st.columns([3, 1, 1])
            with filter_col: crop_filter = st.text_input("Filter snapshots by filename / video stem", "")
            with grid_col: cols_per_row = st.slider("Grid Columns", 2, 8, 5)
            with limit_col: max_display = st.number_input("Max Shown", 20, 500, 120, 20)

            filtered_crops = [c for c in crop_files if crop_filter.lower() in c.name.lower()]
            st.caption(f"Showing **{min(len(filtered_crops), int(max_display))}** of **{len(filtered_crops)}** snapshot(s) from `{crop_files[0].parent}`")

            grid = st.columns(cols_per_row)
            for idx, crop_path in enumerate(filtered_crops[: int(max_display)]):
                with grid[idx % cols_per_row]: st.image(str(crop_path), caption=crop_path.name, use_container_width=True)

            hair_csv_path = crop_files[0].parent / "hair_stats.csv"
            if hair_csv_path.exists():
                st.divider()
                st.markdown("#### 🎨 Mode 4 Hair Color Telemetry (`hair_stats.csv`)")
                with open(hair_csv_path, "r", encoding="utf-8", newline="") as f:
                    st.dataframe(list(csv.DictReader(f)), use_container_width=True)


# -----------------------------------------------------------------------------
# TAB 3: HISTORICAL RUNS
# -----------------------------------------------------------------------------
with tab_history:
    st.subheader("📊 Historical Batch Performance (`logs/run_logs/`)")
    all_jsons = list_run_jsons()
    if not all_jsons: st.info("No historical JSON summaries found yet.")
    else:
        rows = []
        for jf in all_jsons:
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
                yb, qb = d.get("yolo", {}) or {}, d.get("qwen", {}) or {}
                # Canonical keys: frames/seconds. Fall back for older JSON files.
                y_frames = yb.get("frames", yb.get("frames_analyzed", 0))
                y_seconds = yb.get("seconds", yb.get("total_seconds", yb.get("time_s", 0.0)))
                q_frames = qb.get("frames", qb.get("frames_analyzed", 0))
                rows.append({
                    "Run File": jf.name, "Started At": d.get("started_at", ""), "Mode": d.get("mode", ""),
                    "Folder": d.get("folder", ""), "Videos": d.get("total_videos", 0), "Wall Time (s)": round(float(d.get("wall_clock_seconds", 0.0)), 2),
                    "YOLO Model": d.get("yolo_model", ""), "YOLO Frames": y_frames,
                    "YOLO Time (s)": round(float(y_seconds), 2),
                    "Qwen Frames": q_frames, "Qwen Tokens": qb.get("total_tokens", 0), "Delete Mode": d.get("delete_mode", False),
                })
            except Exception: continue
        st.dataframe(rows, use_container_width=True)

        st.divider()
        st.markdown("#### 📜 View Terminal Logs for a Specific Run")
        selected_hist_json = st.selectbox(
            "Select a Run to view its console log:",
            options=[j.name for j in all_jsons],
            format_func=lambda n: f"{n} ({datetime.fromtimestamp((settings.RUN_LOGS_DIR / n).stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')})"
        )

        if selected_hist_json:
            log_file_name = selected_hist_json.replace(".json", ".log")
            log_file_path = settings.RUN_LOGS_DIR / log_file_name
            if log_file_path.exists():
                log_content = log_file_path.read_text(encoding="utf-8")
                st.text_area("Console Log Output", log_content, height=450, disabled=True)
            else:
                st.warning(f"No corresponding .log file found for `{selected_hist_json}`")


# -----------------------------------------------------------------------------
# TAB 4: SINGLE-VIDEO INSPECTOR
# -----------------------------------------------------------------------------
with tab_inspector:
    st.subheader("🔍 Interactive Single-Video Frame & YOLO Tester")
    if not discovered_videos: st.info("Select a valid CCTV video folder in the **Run Pipeline** tab first.")
    else:
        chosen_vid = st.selectbox("Choose a Video to Inspect", discovered_videos, format_func=lambda p: p.name)
        if chosen_vid.suffix.lower() in (".mp4", ".mov", ".mkv"):
            with st.expander("▶️ Built-in Video Player Preview", expanded=False): st.video(str(chosen_vid))

        if st.button("🧪 Stream Sample Frames & Run YOLO Now"):
            with st.spinner(f"Streaming frames from {chosen_vid.name} at {cfg_width}px width..."):
                dur = video.get_video_duration(chosen_vid)
                frame_cfg = getattr(settings, active_mode_meta["frame_cfg_name"])
                num_frames, interval = pipeline._compute_frame_plan(dur, frame_cfg)
                st.write(f"**Duration:** `{dur:.1f}s` · **Planned Frames:** `{num_frames}` (every `{interval:.1f}s` at `{frame_cfg['width']}px` width)")
                yolo_model = load_selected_yolo_model(yolo_model_choice)
                frames_grid = st.columns(3)
                total_detections = 0
                for idx, jpeg_bytes in enumerate(video.stream_frames(chosen_vid, num_frames, interval, frame_cfg["width"])):
                    # stream_frames yields raw JPEG bytes; convert to PIL for
                    # both YOLO and draw_yolo_boxes (which expects an Image).
                    pil_frame = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
                    person_found, conf, elapsed, best_box = person_detector.yolo_detect_person(pil_frame, yolo_model)
                    dets_for_draw = []
                    if person_found and best_box is not None:
                        dets_for_draw.append({"box": best_box, "conf": float(conf)})
                    num_dets = len(dets_for_draw)
                    total_detections += num_dets
                    boxed = draw_yolo_boxes(pil_frame, dets_for_draw)
                    with frames_grid[idx % 3]:
                        st.image(boxed, caption=f"Frame {idx + 1} (~{idx * interval:.1f}s) | {pil_frame.width}x{pil_frame.height}px — {num_dets} person(s)", use_container_width=True)
                st.success(f"Inspection complete for `{chosen_vid.name}`: detected {total_detections} person(s) across {num_frames} sampled frame(s).")