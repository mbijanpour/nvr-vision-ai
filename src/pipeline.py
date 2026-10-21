"""
================================================================================
Two-stage pipeline per video + folder discovery.
================================================================================

Three modes:
  - check_video_person() : returns True / False / None
  - check_video_gender() : returns "female" / "male" / "empty" / None
  - check_video_male()   : returns "male" / "female" / "empty" / None

Each mode uses its own frame-sampling config from config/settings.py:
  - Person mode uses FRAME_CONFIG_PERSON (512px, 7s interval)
  - Gender modes share FRAME_CONFIG_GENDER (768px, 4s interval)
================================================================================
"""

import io
from pathlib import Path

from PIL import Image

from config.settings import (
    FRAME_CONFIG_PERSON,
    FRAME_CONFIG_GENDER,
    VIDEO_EXTENSIONS,
)
from src.analytics import stats
from src.banner import C, cprint
from src.detectors.person import yolo_detect_person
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