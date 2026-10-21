"""
================================================================================
Two-stage pipeline per video + folder discovery.
================================================================================

Four modes:
  - check_video_person()      : returns True / False / None
  - check_video_gender()      : returns "female" / "male" / "empty" / None
  - check_video_male()        : returns "male" / "female" / "empty" / None
  - check_video_face_target() : returns "target_found" / "no_target" /
                                "empty" / None

Each mode uses its own frame-sampling config from config/settings.py:
  - Person mode : FRAME_CONFIG_PERSON  (512px, 7s interval)
  - Gender modes: FRAME_CONFIG_GENDER  (768px, 4s interval)
  - Target mode : FRAME_CONFIG_FACE    (1920px, 4s interval)

Mode 4 (target face match) does not use Qwen. It uses YOLO for person
detection and InsightFace for face recognition. LM Studio is not required.
================================================================================
"""

import io
import time
from pathlib import Path

import numpy as np
from PIL import Image

from config.settings import (
    FRAME_CONFIG_PERSON,
    FRAME_CONFIG_GENDER,
    FRAME_CONFIG_FACE,
    YOLO_CONF_THRESHOLD,
    VIDEO_EXTENSIONS,
)
from src.analytics import stats
from src.banner import C, cprint
from src.detectors.person import yolo_detect_person
from src.face import match_person, effective_threshold
from src.video import get_video_duration, stream_frames
from src.vlm import qwen_confirm_person, qwen_classify_gender, qwen_classify_male


def _compute_frame_plan(duration, frame_cfg):
    """
    Decide how many frames to sample and at what interval.

    Args:
        duration  : video length in seconds
        frame_cfg : dict with interval_seconds, min_frames, max_frames

    Returns (num_frames, interval_seconds) or None if duration is invalid.
    """
    if duration is None or duration <= 0:
        return None

    target_interval = frame_cfg["interval_seconds"]
    min_frames      = frame_cfg["min_frames"]
    max_frames      = frame_cfg["max_frames"]

    if duration <= target_interval * min_frames:
        num_frames = min_frames
    else:
        num_frames = int(duration / target_interval) + 1
        num_frames = min(num_frames, max_frames)

    return (num_frames, duration / num_frames)


# =============================================================================
# Mode 1 — Person detection
# =============================================================================

def check_video_person(video_path, yolo_model):
    """
    Person mode: does this video contain any human?

    Short-circuits on the first Qwen "Yes". Uses FRAME_CONFIG_PERSON
    (512px, 7s interval) — person detection does not need high resolution.

    Returns:
        True   -> at least one frame confirmed a person
        False  -> no frame produced a confirmed person
        None   -> analysis failed (caller should keep the file)
    """
    duration = get_video_duration(video_path)
    plan = _compute_frame_plan(duration, FRAME_CONFIG_PERSON)
    if plan is None:
        cprint("    Could not determine video duration.", C.YELLOW)
        return None
    num_frames, interval = plan
    width = FRAME_CONFIG_PERSON["width"]

    cprint(f"    Duration {duration:.1f}s -> {num_frames} frames "
           f"(every {interval:.1f}s, {width}px wide, streamed)", C.DIM)

    frame_count = 0
    for frame_idx, jpeg_bytes in enumerate(
        stream_frames(video_path, num_frames, interval, width), 1
    ):
        frame_count += 1
        stats.frames_extracted += 1
        tag = f"Frame {frame_idx}/{num_frames}"

        try:
            pil_image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        except Exception as e:
            cprint(f"    {tag}: decode error: {e}", C.RED)
            continue

        person_found, conf, yolo_elapsed = yolo_detect_person(pil_image, yolo_model)

        if not person_found:
            cprint(f"    {tag}: YOLO -> no person "
                   f"({yolo_elapsed*1000:.0f} ms)", C.DIM)
            continue

        cprint(f"    {tag}: YOLO -> PERSON (conf {conf:.2f}, "
               f"{yolo_elapsed*1000:.0f} ms) -> Qwen...",
               C.BRIGHT_YELLOW, bold=True)

        result, qwen_elapsed = qwen_confirm_person(jpeg_bytes)

        if result is None:
            cprint(f"    {tag}: Qwen error, keeping file for safety.", C.YELLOW)
            return None

        if result:
            cprint(f"    {tag}: Qwen -> YES ({qwen_elapsed:.2f}s)",
                   C.BRIGHT_GREEN, bold=True)
            return True

        cprint(f"    {tag}: Qwen -> NO ({qwen_elapsed:.2f}s)", C.BRIGHT_RED)

    if frame_count == 0:
        cprint("    No frames could be streamed.", C.YELLOW)
        return None
    return False


# =============================================================================
# Modes 2 & 3 — Female / male detection (shared implementation)
# =============================================================================

def _check_video_gender_impl(video_path, yolo_model, target, opposite, classify_fn):
    """
    Shared implementation for female/male modes.

    Uses FRAME_CONFIG_GENDER (768px, 4s interval) — gender classification
    needs larger faces than person detection, so it runs at higher
    resolution and with more frames per video.

    Args:
        target       : "female" or "male" — the gender we want to keep
        opposite     : the other gender
        classify_fn  : qwen_classify_gender or qwen_classify_male

    Aggregation policy (any-target-wins):
      - Short-circuit the moment Qwen says `target`.
      - Never short-circuit on `opposite` — a later frame may reveal
        the target gender.
      - Any ambiguity keeps the file (fail-safe).

    Returns:
        target | opposite | "empty" | None
    """
    duration = get_video_duration(video_path)
    plan = _compute_frame_plan(duration, FRAME_CONFIG_GENDER)
    if plan is None:
        cprint("    Could not determine video duration.", C.YELLOW)
        return None
    num_frames, interval = plan
    width = FRAME_CONFIG_GENDER["width"]

    cprint(f"    Duration {duration:.1f}s -> {num_frames} frames "
           f"(every {interval:.1f}s, {width}px wide, streamed)", C.DIM)

    frame_count = 0
    saw_opposite = False
    saw_ambiguous = False

    for frame_idx, jpeg_bytes in enumerate(
        stream_frames(video_path, num_frames, interval, width), 1
    ):
        frame_count += 1
        stats.frames_extracted += 1
        tag = f"Frame {frame_idx}/{num_frames}"

        try:
            pil_image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        except Exception as e:
            cprint(f"    {tag}: decode error: {e}", C.RED)
            continue

        person_found, conf, yolo_elapsed = yolo_detect_person(pil_image, yolo_model)

        if not person_found:
            cprint(f"    {tag}: YOLO -> no person "
                   f"({yolo_elapsed*1000:.0f} ms)", C.DIM)
            continue

        cprint(f"    {tag}: YOLO -> PERSON (conf {conf:.2f}, "
               f"{yolo_elapsed*1000:.0f} ms) -> Qwen...",
               C.BRIGHT_YELLOW, bold=True)

        label, qwen_elapsed = classify_fn(jpeg_bytes)

        if label is None:
            cprint(f"    {tag}: Qwen error -> frame ambiguous", C.YELLOW)
            saw_ambiguous = True
            continue

        if label.lower() == target:
            cprint(f"    {tag}: Qwen -> {label.upper()} ({qwen_elapsed:.2f}s) "
                   f"-- keep, stop scanning", C.BRIGHT_GREEN, bold=True)
            return target

        if label.lower() == opposite:
            cprint(f"    {tag}: Qwen -> {label.upper()} ({qwen_elapsed:.2f}s) "
                   f"-- keep scanning", C.CYAN)
            saw_opposite = True
        else:  # "None"
            cprint(f"    {tag}: Qwen -> AMBIGUOUS ({qwen_elapsed:.2f}s) "
                   f"-- will keep for safety", C.YELLOW)
            saw_ambiguous = True

    if frame_count == 0:
        cprint("    No frames could be streamed.", C.YELLOW)
        return None
    if saw_ambiguous:
        return None
    if saw_opposite:
        return opposite
    return "empty"


def check_video_gender(video_path, yolo_model):
    """
    Female mode: does this video contain a female?

    Returns:
        "female" -> at least one frame confirmed a female (KEEP)
        "male"   -> only males confirmed, no female, no ambiguity
        "empty"  -> no person detected in any frame
        None     -> analysis failed or ambiguous (caller keeps file)
    """
    return _check_video_gender_impl(
        video_path, yolo_model, "female", "male", qwen_classify_gender
    )


def check_video_male(video_path, yolo_model):
    """
    Male mode: does this video contain a male?

    Returns:
        "male"   -> at least one frame confirmed a male (KEEP)
        "female" -> only females confirmed, no male, no ambiguity
        "empty"  -> no person detected in any frame
        None     -> analysis failed or ambiguous (caller keeps file)
    """
    return _check_video_gender_impl(
        video_path, yolo_model, "male", "female", qwen_classify_male
    )


# =============================================================================
# Mode 4 — Target face match (flag-only, never deletes)
# =============================================================================

def _crop_person(frame_bgr, box, pad_top_pct=0.05):
    """
    Crop a YOLO person bounding box from a full-resolution BGR frame.

    Adds a small top pad because heads are often near or at the top
    edge of the YOLO box, and SCRFD benefits from a little headroom.

    Returns the cropped BGR numpy array, or None if the box is degenerate.
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box.astype(int)
    pad = int((y2 - y1) * pad_top_pct)
    x1 = max(0, x1)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2)
    y2 = min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame_bgr[y1:y2, x1:x2]


def check_video_face_target(video_path, yolo_model,
                            target_embedding, face_app,
                            threshold=0.5, matches_dir=None):
    """
    Target mode: does this video contain a specific person (by face)?

    Uses YOLO for person detection, then SCRFD + ArcFace for face
    recognition. Qwen is not used. LM Studio is not required.

    Short-circuits on the first match. Saves the matching person crop
    to matches_dir if provided (for visual verification).

    Aggregation policy (any-match-wins):
      - Any single person in any single frame matching the target
        flags the whole video.
      - Scanning stops the moment a match is found.

    Returns:
        "target_found" -> at least one frame matched the target
        "no_target"    -> at least one person detected, no match
        "empty"        -> no person detected in any frame
        None           -> analysis error (caller keeps the file)
    """
    duration = get_video_duration(video_path)
    plan = _compute_frame_plan(duration, FRAME_CONFIG_FACE)
    if plan is None:
        cprint("    Could not determine video duration.", C.YELLOW)
        return None
    num_frames, interval = plan
    width = FRAME_CONFIG_FACE["width"]

    cprint(f"    Duration {duration:.1f}s -> {num_frames} frames "
           f"(every {interval:.1f}s, {width}px wide, streamed)", C.DIM)

    frame_count = 0
    persons_total = 0

    for frame_idx, jpeg_bytes in enumerate(
        stream_frames(video_path, num_frames, interval, width), 1
    ):
        frame_count += 1
        stats.frames_extracted += 1
        tag = f"Frame {frame_idx}/{num_frames}"

        try:
            pil_image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        except Exception as e:
            cprint(f"    {tag}: decode error: {e}", C.RED)
            continue

        # Full-resolution BGR frame — face recognition needs the pixels.
        frame_bgr = np.array(pil_image)[:, :, ::-1]

        # YOLO person detection. Tracked manually because we need the
        # bounding boxes, which yolo_detect_person does not return.
        t0 = time.perf_counter()
        results = yolo_model(
            pil_image, conf=YOLO_CONF_THRESHOLD, verbose=False
        )[0]
        yolo_elapsed = time.perf_counter() - t0
        stats.yolo_frames += 1
        stats.yolo_time += yolo_elapsed

        if results.boxes is None or len(results.boxes) == 0:
            cprint(f"    {tag}: YOLO -> no person "
                   f"({yolo_elapsed*1000:.0f} ms)", C.DIM)
            continue

        xyxy = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()
        person_boxes = xyxy[classes == 0]

        if len(person_boxes) == 0:
            cprint(f"    {tag}: YOLO -> no person "
                   f"({yolo_elapsed*1000:.0f} ms)", C.DIM)
            continue

        persons_total += len(person_boxes)
        cprint(f"    {tag}: YOLO -> {len(person_boxes)} person(s) "
               f"({yolo_elapsed*1000:.0f} ms) -> face matching...",
               C.BRIGHT_YELLOW, bold=True)

        for person_idx, box in enumerate(person_boxes, 1):
            crop = _crop_person(frame_bgr, box)
            if crop is None:
                continue

            matched, method, score, face_size = match_person(
                crop, target_embedding, face_app, threshold
            )

            if face_size == 0:
                cprint(f"      person {person_idx}: no face detected", C.DIM)
                continue

            stats.faces_detected += 1
            eff = effective_threshold(threshold, face_size)

            if matched:
                stats.matches_found += 1
                cprint(f"      person {person_idx}: MATCH "
                       f"(sim {score:.3f}, face {face_size}px, "
                       f"eff thresh {eff:.3f}) "
                       f"-- keep, stop scanning",
                       C.BRIGHT_GREEN, bold=True)

                # Save the matching person crop for visual verification.
                if matches_dir is not None:
                    try:
                        matches_dir = Path(matches_dir)
                        matches_dir.mkdir(parents=True, exist_ok=True)
                        fname = (
                            f"{Path(video_path).stem}"
                            f"__f{frame_idx}__p{person_idx}"
                            f"__sim{score:.3f}__{face_size}px.jpg"
                        )
                        rgb = crop[:, :, ::-1]
                        Image.fromarray(rgb).save(
                            str(matches_dir / fname), quality=90
                        )
                    except Exception as e:
                        cprint(f"      WARN: could not save match crop: {e}",
                               C.YELLOW)

                return "target_found"

            cprint(f"      person {person_idx}: no match "
                   f"(sim {score:.3f}, face {face_size}px, "
                   f"eff thresh {eff:.3f})", C.DIM)

    if frame_count == 0:
        cprint("    No frames could be streamed.", C.YELLOW)
        return None
    if persons_total == 0:
        return "empty"
    return "no_target"


# =============================================================================
# Folder discovery
# =============================================================================

def find_videos(folder):
    """
    Return a sorted list of video files in the given folder.

    Matches both lowercase and uppercase extensions. Only scans the top
    level; does not recurse into subfolders.
    """
    videos = []
    for ext in VIDEO_EXTENSIONS:
        videos.extend(folder.glob(f"*{ext}"))
        videos.extend(folder.glob(f"*{ext.upper()}"))
    return sorted(set(videos))