"""
================================================================================
Two-stage pipeline per video + folder discovery.
================================================================================

Ties together frame streaming, YOLO pre-filtering, and Qwen confirmation
for a single video. Also provides folder scanning helpers used by the CLI.
================================================================================
"""

import io
from pathlib import Path

from PIL import Image

from config.settings import (
    FRAME_INTERVAL_SECONDS,
    MIN_FRAMES,
    MAX_FRAMES,
    FRAME_WIDTH,
    VIDEO_EXTENSIONS,
)
from src.analytics import stats
from src.banner import C, cprint
from src.detectors.person import yolo_detect_person
from src.video import get_video_duration, stream_frames
from src.vlm import qwen_confirm_person


def check_video_two_stage(video_path, yolo_model):
    """
    Run the full two-stage pipeline on a single video.

    Args:
        video_path (str): Path to the video file.
        yolo_model (YOLO): A loaded Ultralytics YOLO model.

    Returns:
        bool or None:
            True  -> a human was confirmed by both YOLO and Qwen
            False -> no frame produced a confirmed human
            None  -> analysis failed (caller should keep the file)
    """
    # --- Decide how many frames to sample based on duration ---------------
    duration = get_video_duration(video_path)
    if duration is None or duration <= 0:
        cprint("    Could not determine video duration.", C.YELLOW)
        return None

    if duration <= FRAME_INTERVAL_SECONDS * MIN_FRAMES:
        num_frames = MIN_FRAMES
    else:
        num_frames = int(duration / FRAME_INTERVAL_SECONDS) + 1
        num_frames = min(num_frames, MAX_FRAMES)

    interval = duration / num_frames
    cprint(f"    Duration {duration:.1f}s -> {num_frames} frames "
           f"(every {interval:.1f}s, {FRAME_WIDTH}px wide, streamed)", C.DIM)

    # --- Iterate over streamed frames -------------------------------------
    frame_count = 0
    for frame_idx, jpeg_bytes in enumerate(
        stream_frames(video_path, num_frames, interval, FRAME_WIDTH), 1
    ):
        frame_count += 1
        stats.frames_extracted += 1
        tag = f"Frame {frame_idx}/{num_frames}"

        # Decode JPEG to PIL Image for YOLO. Qwen receives raw bytes directly.
        try:
            pil_image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        except Exception as e:
            cprint(f"    {tag}: decode error: {e}", C.RED)
            continue

        # --- Stage 1: YOLO -------------------------------------------------
        person_found, conf, yolo_elapsed = yolo_detect_person(pil_image, yolo_model)

        if not person_found:
            cprint(f"    {tag}: YOLO -> no person "
                   f"(took {yolo_elapsed*1000:.0f} ms)", C.DIM)
            continue

        cprint(f"    {tag}: YOLO -> PERSON DETECTED "
               f"(conf {conf:.2f}, took {yolo_elapsed*1000:.0f} ms)",
               C.BRIGHT_YELLOW, bold=True)
        cprint(f"    {tag}: -> sending to Qwen for confirmation...", C.CYAN)

        # --- Stage 2: Qwen -------------------------------------------------
        result, qwen_elapsed = qwen_confirm_person(jpeg_bytes)

        if result is None:
            cprint(f"    {tag}: Qwen error, keeping file for safety.", C.YELLOW)
            return None

        if result:
            cprint(f"    {tag}: Qwen -> YES, human confirmed "
                   f"(took {qwen_elapsed:.2f}s)", C.BRIGHT_GREEN, bold=True)
            return True
        else:
            cprint(f"    {tag}: Qwen -> NO, YOLO false positive "
                   f"(took {qwen_elapsed:.2f}s)", C.BRIGHT_RED)

    if frame_count == 0:
        cprint("    No frames could be streamed from this video.", C.YELLOW)
        return None

    return False


def find_videos(folder):
    """
    Return a sorted list of video files in the given folder.

    Matches both lowercase and uppercase extensions. Only scans the top
    level; does not recurse into subfolders.

    Args:
        folder (Path): The folder to scan.

    Returns:
        list[Path]: Sorted, de-duplicated list of matching files.
    """
    videos = []
    for ext in VIDEO_EXTENSIONS:
        videos.extend(folder.glob(f"*{ext}"))
        videos.extend(folder.glob(f"*{ext.upper()}"))
    return sorted(set(videos))