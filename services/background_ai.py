import sys
from pathlib import Path

# 1. Ensure project root is on sys.path so 'src' and 'config' can be found
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os
import time
import queue
import threading
import requests
from requests.auth import HTTPDigestAuth
from datetime import datetime
import io
import numpy as np
from PIL import Image, ImageDraw

# 2. Load environment variables (NVR credentials)
from dotenv import load_dotenv
load_dotenv()

# 3. Local imports
from config.settings import MODEL_PATH, YOLO_CONF_THRESHOLD, LOGS_DIR  # <-- This fixes LOGS_DIR
from src.banner import C, cprint, print_banner
from src.detectors.person import yolo_detect_person
from src.vlm import qwen_confirm_person
from ultralytics import YOLO

# =============================================================================
# CONFIGURATION
# =============================================================================
NVR_CREDENTIALS = {
    os.getenv("NVR1_IP"): {"user": os.getenv("NVR1_USER"), "pass": os.getenv("NVR1_PASS")},
    os.getenv("NVR2_IP"): {"user": os.getenv("NVR2_USER"), "pass": os.getenv("NVR2_PASS")}
}
# Clean up any NVRs that weren't set in the .env file
NVR_CREDENTIALS = {k: v for k, v in NVR_CREDENTIALS.items() if k is not None}

ALERTS_DIR = LOGS_DIR / "alerts"
USE_QWEN = True  # Set to False if you only want YOLO
DEBOUNCE_SECONDS = 15  # Wait 15s before alerting for the same camera again

# =============================================================================
# WORKER & QUEUE
# =============================================================================
# This queue holds motion events. The listener threads push to it,
# and the AI worker thread pulls from it.
motion_queue = queue.Queue(maxsize=100)

# Keep track of the last alert time for each camera to prevent spamming
last_alert_time = {}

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
    except Exception as e:
        print(f"[-] Snapshot failed for {nvr_ip} Ch{channel}: {e}")
        return None

def ai_worker(yolo_model):
    """Pulls motion events from the queue and runs AI on them."""
    cprint("[+] AI Worker thread started. Waiting for motion events...", C.CYAN)
    
    while True:
        try:
            # Get an event from the queue
            event = motion_queue.get(timeout=1)
            nvr_ip, channel = event
            
            # Debounce: Skip if we just processed this camera recently
            cam_key = f"{nvr_ip}_Ch{channel}"
            now = time.time()
            if cam_key in last_alert_time and (now - last_alert_time[cam_key]) < DEBOUNCE_SECONDS:
                motion_queue.task_done()
                continue
            
            last_alert_time[cam_key] = now
            
            # 1. Grab Snapshot
            jpeg_bytes = get_snapshot(nvr_ip, channel)
            if not jpeg_bytes:
                motion_queue.task_done()
                continue
                
            pil_image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
            
            # 2. Run YOLO
            t0 = time.perf_counter()
            person_found, conf, _, best_box = yolo_detect_person(pil_image, yolo_model)
            yolo_time = (time.perf_counter() - t0) * 1000

            # --- SAVE LIVE INSPECTION FRAME ---
            try:
                # Create a copy to draw on
                draw_img = pil_image.copy()
                draw = ImageDraw.Draw(draw_img)
                
                # Draw the box if a person was found
                if person_found and best_box is not None:
                    x1, y1, x2, y2 = map(int, best_box)
                    draw.rectangle([x1, y1, x2, y2], outline="#22c55e", width=4)
                    draw.text((x1 + 5, max(0, y1 - 15)), f"Person {conf:.2f}", fill="#22c55e")
                else:
                    # If no person, write "No Person" on the frame
                    draw.text((20, 20), "YOLO: No Person", fill="#ef4444")
                    
                # Save it to a static file so the dashboard can pick it up
                ALERTS_DIR.mkdir(parents=True, exist_ok=True)
                draw_img.save(ALERTS_DIR / "latest_inspection.jpg", quality=85)
            except Exception as e:
                pass # Don't crash the worker if image saving fails
            # ----------------------------------
            
            if not person_found:
                cprint(f"    [{nvr_ip} Ch{channel}] Motion ignored (YOLO: no person, {yolo_time:.0f}ms)", C.DIM)
                motion_queue.task_done()
                continue
                
            cprint(f"    [{nvr_ip} Ch{channel}] YOLO found a person (conf {conf:.2f}) -> Running Qwen...", C.BRIGHT_YELLOW)
            
            # 3. Run Qwen (if enabled)
            is_confirmed = True
            if USE_QWEN:
                result, qwen_time = qwen_confirm_person(jpeg_bytes)
                if result is None:
                    cprint(f"    [{nvr_ip} Ch{channel}] Qwen error, skipping.", C.RED)
                    is_confirmed = False
                elif not result:
                    cprint(f"    [{nvr_ip} Ch{channel}] Qwen says NO (ignored, {qwen_time:.2f}s)", C.YELLOW)
                    is_confirmed = False
                else:
                    cprint(f"    [{nvr_ip} Ch{channel}] Qwen CONFIRMED YES ({qwen_time:.2f}s)", C.BRIGHT_GREEN)
            
            # 4. Save the alert
            if is_confirmed:
                ALERTS_DIR.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = ALERTS_DIR / f"NVR_{nvr_ip}_Ch{channel:02d}_{timestamp}.jpg"
                pil_image.save(filename, quality=90)
                cprint(f"    [!] ALERT SAVED: {filename.name}", C.BRIGHT_RED, bold=True)
            
            motion_queue.task_done()
            
        except queue.Empty:
            continue
        except Exception as e:
            cprint(f"[-] Worker error: {e}", C.RED)

# =============================================================================
# LISTENER THREADS
# =============================================================================
def listen_to_nvr(nvr_ip):
    """Connects to the NVR event stream and pushes motion starts to the queue."""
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
                            # index 0 = Channel 1
                            ch_num = int(part.split('=')[1]) + 1
                            break
                    
                    if ch_num:
                        # Push to queue non-blocking
                        try:
                            motion_queue.put_nowait((nvr_ip, ch_num))
                        except queue.Full:
                            pass # Ignore if queue is backed up
                            
        except Exception as e:
            time.sleep(5) # Wait before reconnecting

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print_banner()
    cprint("Starting Background Motion AI Service", C.BRIGHT_WHITE, bold=True)
    
    if MODEL_PATH is None:
        cprint("ERROR: YOLO model not found.", C.RED)
        exit(1)
        
    cprint("Loading YOLO model...", C.BLUE)
    yolo_model = YOLO(str(MODEL_PATH))
    
    # Start the AI worker thread
    worker_thread = threading.Thread(target=ai_worker, args=(yolo_model,), daemon=True)
    worker_thread.start()
    
    # Start a listener thread for each NVR
    for ip in NVR_CREDENTIALS.keys():
        listener = threading.Thread(target=listen_to_nvr, args=(ip,), daemon=True)
        listener.start()
    
    # Keep the main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        cprint("\nShutting down...", C.YELLOW)