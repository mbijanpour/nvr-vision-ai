"""
================================================================================
Stage 1: YOLO person detection (fast pre-filter).
================================================================================

Runs on every extracted frame. Only frames that YOLO flags as containing
a person get forwarded to the slower VLM confirmation stage.

To add other detectors in the future (car, face, etc.), copy this file,
change PERSON_CLASS_ID to the target COCO class, and wire it into
src/pipeline.py.
================================================================================
"""

import time

from config.settings import PERSON_CLASS_ID, YOLO_CONF_THRESHOLD
from src.analytics import stats


def yolo_detect_person(pil_image, model):
    """
    Run YOLO on a frame and check whether a person is present.

    Args:
        pil_image (PIL.Image): The frame to analyze (RGB).
        model (YOLO): A loaded Ultralytics YOLO model.

    Returns:
        tuple: (person_found, confidence, elapsed_seconds, best_box)
            person_found (bool): True if a person was detected above threshold.
            confidence (float):  Best confidence score, 0.0 if no detection.
            elapsed_seconds (float): Wall time spent in YOLO for this frame.
            best_box (np.ndarray or None): [x1, y1, x2, y2] bounding box of
                the highest-confidence person, or None if no person found.
                Callers that don't need the box can ignore the fourth value.
    """
    t0 = time.perf_counter()
    results = model(pil_image, conf=YOLO_CONF_THRESHOLD, verbose=False)[0]
    elapsed = time.perf_counter() - t0

    # Update the shared analytics counters.
    stats.yolo_frames += 1
    stats.yolo_time += elapsed

    # Keep the highest-confidence person detection (there may be several).
    best_conf = 0.0
    best_box = None
    for box in results.boxes:
        if int(box.cls[0]) == PERSON_CLASS_ID:
            conf = float(box.conf[0])
            if conf > best_conf:
                best_conf = conf
                best_box = box.xyxy[0].cpu().numpy()

    return (best_conf > 0, best_conf, elapsed, best_box)