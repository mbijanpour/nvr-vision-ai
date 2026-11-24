import sys
from pathlib import Path

# 1. Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os
import time
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
import requests
from requests.auth import HTTPDigestAuth
from datetime import datetime
import io
import argparse
import numpy as np
from PIL import Image, ImageDraw

from dotenv import load_dotenv
load_dotenv()

from config.settings import (
    MODEL_PATH,
    YOLO_CONF_THRESHOLD,
    LOGS_DIR,
    FACE_DB_PATH,
    KNOWN_FACE_THRESHOLD,
)
from src.banner import C, cprint, print_banner
from src.analytics import stats
from src.detectors.person import yolo_detect_person
from src.face import (
    RecognitionCache,
    load_arcface_model,
    load_face_detector,
    match_known_face,
)
from src.vlm import qwen_confirm_person
from services.face_db import load_face_database
from ultralytics import YOLO

# Per-camera identity caches for recognition throttling. Background AI works
# one snapshot per event, so cache ages are counted in seconds (frame_idx is
# wall-clock time) rather than video frames.
_face_caches = {}
_face_caches_lock = threading.Lock()


def _camera_face_cache(cam_key):
    """Return the shared RecognitionCache for one camera, creating it once."""
    with _face_caches_lock:
        cache = _face_caches.get(cam_key)
        if cache is None:
            cache = RecognitionCache()
            _face_caches[cam_key] = cache
        return cache

# =============================================================================
# CONFIGURATION
# =============================================================================
NVR_CREDENTIALS = {
    os.getenv("NVR1_IP"): {"user": os.getenv("NVR1_USER"), "pass": os.getenv("NVR1_PASS")},
    os.getenv("NVR2_IP"): {"user": os.getenv("NVR2_USER"), "pass": os.getenv("NVR2_PASS")}
}
NVR_CREDENTIALS = {k: v for k, v in NVR_CREDENTIALS.items() if k is not None}

ALERTS_DIR = LOGS_DIR / "alerts"
LIVE_FRAMES_DIR = LOGS_DIR / "alerts" / "live"

USE_QWEN = True
DEBOUNCE_SECONDS = 30  # Increased to 30s to prevent hallway spam
NUM_WORKERS = 4        # Hardcoded to 4 as requested

# =============================================================================
# THREADING & QUEUE SETUP
# =============================================================================
motion_queue = queue.Queue(maxsize=100)

# A set to keep track of cameras currently being processed to prevent duplicates
active_cameras = set()
active_cameras_lock = threading.Lock()

# Keep track of the last alert time for each camera to prevent spamming.
# Written from several worker threads (one per camera), so guard it.
last_alert_time = {}
last_alert_time_lock = threading.Lock()

def get_snapshot(nvr_ip, channel):
    """Fetches a single JPEG snapshot from the NVR."""
    creds = NVR_CREDENTIALS[nvr_ip]
    url = f"http://{nvr_ip}/cgi-bin/snapshot.cgi?channel={channel}"
    try:
        response = requests.get(
            url, 
            auth=HTTPDigestAuth(creds["user"], creds["pass"]), 
            timeout=3
        )
        response.raise_for_status()
        return response.content
    except Exception:
        return None

def _crop_best_person(pil_image, best_box, pad_top_pct=0.10):
    """
    Crop the highest-confidence person box from a PIL frame.

    A little padding above the head is included so a face sitting near the
    top edge of the YOLO box is not clipped before the face detector runs.

    Returns:
        numpy BGR crop, or None if the box is degenerate.
    """
    width, height = pil_image.size
    x1, y1, x2, y2 = [float(v) for v in best_box[:4]]
    box_h = max(1.0, y2 - y1)

    x1 = int(max(0, x1))
    y1 = int(max(0, y1 - box_h * pad_top_pct))
    x2 = int(min(width, x2))
    y2 = int(min(height, y2))

    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    crop_rgb = np.array(pil_image.crop((x1, y1, x2, y2)))
    return crop_rgb[:, :, ::-1].copy()


def process_motion_event(nvr_ip, channel, yolo_model, face_db=None,
                         face_detector=None, arcface_model=None,
                         cleanup_live=True):
    """
    Processes a single motion event (runs in a thread).

    Identity hierarchy:
      1. KNOWN face  -> save KNOWN_<name>_<timestamp>.jpg and skip Qwen
                        entirely (the identity is already confirmed).
      2. UNKNOWN / no face -> run the Qwen VLM; if it confirms a person,
                        save UNKNOWN_<timestamp>.jpg.
    """
    cam_key = f"{nvr_ip}_Ch{channel}"
    
    # 1. DEDUPLICATION: If this camera is already being processed, skip it.
    with active_cameras_lock:
        if cam_key in active_cameras:
            return 
        active_cameras.add(cam_key)
        
    try:
        # 2. DEBOUNCE: Skip if we just alerted for this camera recently
        now = time.time()
        with last_alert_time_lock:
            last_seen = last_alert_time.get(cam_key)
        if last_seen is not None and (now - last_seen) < DEBOUNCE_SECONDS:
            return
        
        # 3. Grab Snapshot
        jpeg_bytes = get_snapshot(nvr_ip, channel)
        if not jpeg_bytes:
            return

        try:
            pil_image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        except Exception as e:
            cprint(f"    [{nvr_ip} Ch{channel}] Snapshot decode error: {e}", C.RED)
            return
        
        # 4. Run YOLO
        t0 = time.perf_counter()
        person_found, conf, _, best_box = yolo_detect_person(pil_image, yolo_model)
        yolo_time = (time.perf_counter() - t0) * 1000

        # 5. Tier 1: known-face match on the best person crop.
        matched_name = "Unknown"
        face_score = 0.0
        face_size = 0

        if person_found and best_box is not None:
            crop_bgr = _crop_best_person(pil_image, best_box)
            if crop_bgr is not None:
                try:
                    # Throttle: reuse a nearby identity from the last few
                    # seconds instead of paying 1.5-2s for ArcFace again.
                    cache = _camera_face_cache(cam_key)
                    hits_before = stats.face_cache_hits
                    matched_name, face_score, face_size = match_known_face(
                        crop_bgr,
                        face_db or {"people": {}},
                        face_detector,
                        arcface_model,
                        KNOWN_FACE_THRESHOLD,
                        face_cache=cache,
                        frame_idx=int(now),
                        # Absolute body position keeps the key stable across
                        # snapshots on a fixed camera; the face may be 0px.
                        centroid_offset=(float(best_box[0]), float(best_box[1])),
                    )
                    if stats.face_cache_hits > hits_before:
                        cprint(f"    [{nvr_ip} Ch{channel}] CACHED MATCH: "
                               f"{matched_name} ({face_score:.3f})", C.CYAN)
                    else:
                        cprint(f"    [{nvr_ip} Ch{channel}] FRESH MATCH: "
                               f"{matched_name} ({face_score:.3f})", C.DIM)
                except Exception as e:
                    cprint(f"    [{nvr_ip} Ch{channel}] Face match error: {e}",
                           C.YELLOW)
                    matched_name, face_score, face_size = "Unknown", 0.0, 0

        # --- SAVE LIVE INSPECTION FRAME (labelled with identity) ---
        try:
            draw_img = pil_image.copy()
            draw = ImageDraw.Draw(draw_img)
            
            if person_found and best_box is not None:
                x1, y1, x2, y2 = map(int, best_box)
                if matched_name != "Unknown":
                    label = f"{matched_name} {face_score:.2f}"
                    color = "#22c55e"
                elif face_size > 0:
                    label = f"Unknown {face_score:.2f}"
                    color = "#ef4444"
                else:
                    label = f"Person {conf:.2f}"
                    color = "#f59e0b"
                draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                draw.text((x1 + 5, max(0, y1 - 15)), label, fill=color)
            else:
                draw.text((20, 20), "YOLO: No Person", fill="#ef4444")
                
            LIVE_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = time.time()
            frame_path = LIVE_FRAMES_DIR / f"frame_{timestamp}.jpg"
            draw_img.save(frame_path, quality=85)
            
            # ONLY CLEAN UP IF ENABLED
            if cleanup_live:
                for old_frame in LIVE_FRAMES_DIR.glob("frame_*.jpg"):
                    try:
                        if timestamp - old_frame.stat().st_mtime > 10:
                            old_frame.unlink()
                    except Exception:
                        pass
        except Exception as e:
            cprint(f"    [{nvr_ip} Ch{channel}] Live frame save failed: {e}",
                   C.DIM)
        # ----------------------------------

        if not person_found:
            cprint(f"    [{nvr_ip} Ch{channel}] Motion ignored (YOLO: no person, {yolo_time:.0f}ms)", C.DIM)
            return

        ALERTS_DIR.mkdir(parents=True, exist_ok=True)
        alert_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 6. KNOWN FACE: alert immediately, never call Qwen.
        if matched_name != "Unknown":
            safe_name = "".join(
                char if char.isalnum() or char in "-_" else "_"
                for char in matched_name
            ).strip("_") or "person"
            filename = (ALERTS_DIR /
                        f"KNOWN_{safe_name}_{nvr_ip}_Ch{channel:02d}_{alert_ts}.jpg")
            try:
                pil_image.save(filename, quality=90)
                with last_alert_time_lock:
                    last_alert_time[cam_key] = now
                cprint(f"    [{nvr_ip} Ch{channel}] KNOWN FACE: {matched_name} "
                       f"(sim {face_score:.3f}, face {face_size}px) "
                       f"-> Qwen skipped", C.BRIGHT_GREEN, bold=True)
                cprint(f"    [!] ALERT SAVED: {filename.name}",
                       C.BRIGHT_GREEN, bold=True)
            except Exception as e:
                cprint(f"    [{nvr_ip} Ch{channel}] Could not save KNOWN alert: "
                       f"{e}", C.RED)
            return

        cprint(f"    [{nvr_ip} Ch{channel}] Person detected (conf {conf:.2f}, "
               f"face {face_size}px, best sim {face_score:.2f}) -> Running Qwen...",
               C.BRIGHT_YELLOW)
        
        # 7. Run Qwen for the unknown path
        is_confirmed = True
        vlm_error = False
        if USE_QWEN:
            result, qwen_time = qwen_confirm_person(jpeg_bytes)
            if result is None:
                # LM Studio offline/timeout: keep the evidence like the batch
                # pipeline does, but flag it so the alert is not mistaken for a
                # confirmed detection.
                vlm_error = True
                cprint(f"    [{nvr_ip} Ch{channel}] Qwen error - saving alert as "
                       f"UNKNOWN (fail-safe)", C.YELLOW, bold=True)
            elif not result:
                cprint(f"    [{nvr_ip} Ch{channel}] Qwen says NO (ignored, {qwen_time:.2f}s)", C.YELLOW)
                is_confirmed = False
            else:
                cprint(f"    [{nvr_ip} Ch{channel}] Qwen CONFIRMED YES ({qwen_time:.2f}s)", C.BRIGHT_GREEN)
        
        # 8. Save the UNKNOWN alert
        if is_confirmed:
            suffix = "_vlm_error" if vlm_error else ""
            filename = ALERTS_DIR / f"UNKNOWN_{nvr_ip}_Ch{channel:02d}_{alert_ts}{suffix}.jpg"
            try:
                pil_image.save(filename, quality=90)
                with last_alert_time_lock:
                    last_alert_time[cam_key] = now
                cprint(f"    [!] ALERT SAVED: {filename.name}", C.BRIGHT_RED, bold=True)
            except Exception as e:
                cprint(f"    [{nvr_ip} Ch{channel}] Could not save UNKNOWN alert: "
                       f"{e}", C.RED)
            
    except Exception as e:
        cprint(f"[-] Error processing {cam_key}: {e}", C.RED)
    finally:
        with active_cameras_lock:
            active_cameras.discard(cam_key)

def ai_manager(yolo_model, face_db=None, face_detector=None,
               arcface_model=None, cleanup_live=True):
    cprint(f"[+] AI Manager started. Using {NUM_WORKERS} concurrent worker threads.", C.CYAN)
    
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        while True:
            try:
                nvr_ip, channel = motion_queue.get(timeout=1)
                executor.submit(
                    process_motion_event, nvr_ip, channel, yolo_model,
                    face_db, face_detector, arcface_model, cleanup_live,
                )
                motion_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                cprint(f"[-] Manager error: {e}", C.RED)

def listen_to_nvr(nvr_ip):
    creds = NVR_CREDENTIALS[nvr_ip]
    url = f"http://{nvr_ip}/cgi-bin/eventManager.cgi?action=attach&codes=[VideoMotion]"
    
    while True:
        try:
            cprint(f"[+] Connecting to event stream on {nvr_ip}...", C.CYAN)
            response = requests.get(
                url, 
                auth=HTTPDigestAuth(creds["user"], creds["pass"]), 
                stream=True, 
                timeout=None
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if not line:
                    continue
                decoded_line = line.decode('utf-8')
                
                if "action=Start" in decoded_line:
                    parts = decoded_line.split(';')
                    ch_num = None
                    for part in parts:
                        if part.startswith("index="):
                            ch_num = int(part.split('=')[1]) + 1
                            break
                    
                    if ch_num:
                        try:
                            motion_queue.put_nowait((nvr_ip, ch_num))
                        except queue.Full:
                            pass 
                            
        except Exception:
            time.sleep(5)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-clean", action="store_true", help="Keep all live frames")
    args = parser.parse_args()

    print_banner()
    cprint("Starting Background Motion AI Service (Multithreaded)", C.BRIGHT_WHITE, bold=True)
    
    if MODEL_PATH is None:
        cprint("ERROR: YOLO model not found.", C.RED)
        exit(1)
        
    cprint("Loading YOLO model...", C.BLUE)
    yolo_model = YOLO(str(MODEL_PATH))

    # ---------------------------------------------------------------------
    # Known-faces database + face models are loaded ONCE for the process.
    # If anything is missing we degrade gracefully to Qwen-only alerts
    # instead of killing the motion service.
    # ---------------------------------------------------------------------
    face_db = {"people": {}}
    face_detector = None
    arcface_model = None

    try:
        loaded_db = load_face_database(FACE_DB_PATH)
        people = loaded_db.get("people") or {}
        if not people:
            cprint(f"[!] Face database empty or missing ({FACE_DB_PATH}).",
                   C.YELLOW)
            cprint("    Known-face matching is OFF; Qwen handles every alert.",
                   C.YELLOW)
        else:
            cprint(f"[+] Face database loaded: {len(people)} known person(s).",
                   C.GREEN)
            cprint("Loading YOLOv8-Face detector...", C.BLUE)
            face_detector = load_face_detector()
            cprint("Loading InsightFace ArcFace model...", C.BLUE)
            arcface_model = load_arcface_model()
            face_db = loaded_db
    except Exception as e:
        cprint(f"[!] Known-face matching disabled: {e}", C.YELLOW)
        face_db, face_detector, arcface_model = {"people": {}}, None, None

    manager_thread = threading.Thread(
        target=ai_manager,
        args=(yolo_model, face_db, face_detector, arcface_model,
              not args.no_clean),
        daemon=True,
    )
    manager_thread.start()
    
    for ip in NVR_CREDENTIALS.keys():
        listener = threading.Thread(target=listen_to_nvr, args=(ip,), daemon=True)
        listener.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        cprint("\nShutting down...", C.YELLOW)
