"""
================================================================================
Two-stage pipeline per video + folder discovery.
================================================================================

Six modes (authoritative numbering lives in MODES, src/cli.py):
  - check_video_person()      : Mode 1, True / False / None
                                (YOLO + Qwen confirmation; optionally saves
                                 a person crop per confirmed video)
  - check_video_person_yolo() : Mode 2, True / False / None
                                (YOLO only; no LM Studio; optionally saves
                                 a person crop per detected video)
  - check_video_male()        : Mode 3, "male" / "female" / "empty" / None
  - check_video_gender()      : Mode 4, "female" / "male" / "empty" / None
  - check_video_face_target() : Mode 5, one of:
        "target_found"      — face match (high confidence)
        "target_found_hair" — hair match only (medium confidence)
        "no_target"         — person detected, nothing matched
        "empty"             — no person detected
        None                — analysis error (caller keeps the file)
  - check_video_face_capture(): Mode F, "faces_found" / "empty" / None

Each mode uses its own frame-sampling config from config/settings.py:
  - Person modes: FRAME_CONFIG_PERSON  (1024px, 3s interval)
  - Gender modes: FRAME_CONFIG_GENDER  (768px, 4s interval)
  - Face modes  : FRAME_CONFIG_FACE    (1920px, 2s interval)

Mode 1 (YOLO + Qwen) optionally saves a snippet of the confirmed human
to a per-run directory under logs/person_matches/run_YYYYMMDD_HHMMSS/.

Mode 2 (YOLO only) optionally saves a snippet of the detected human to
logs/yolo_person_matches/run_YYYYMMDD_HHMMSS/. Same crop format and
naming as mode 1, different directory — so you can compare the two
side by side to see where YOLO alone disagrees with YOLO + Qwen.

Mode 5 does not use Qwen. It uses YOLO for person detection and
InsightFace for face recognition. LM Studio is not required.

Mode 5 is flag-only and never deletes, and its face match short-circuits:
the moment a face crosses KNOWN_FACE_THRESHOLD, the video is flagged as
"target_found" and scanning stops. The hair tier does NOT short-circuit —
a hair signal alone is weaker, so we count how many frames have a hair
match and only flag the whole video at the end if the count reaches
HAIR_MATCH_MIN_FRAMES. NOTE: the hair tier is disabled via
HAIR_MATCH_THRESHOLD = 1.01 in config/settings.py. The code path exists but
is unreachable. CSV logging (hair_stats.csv) continues to work.
================================================================================
"""

import functools
import gc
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
    HAIR_MATCH_THRESHOLD,
    HAIR_MATCH_MIN_FRAMES,
    KNOWN_FACE_THRESHOLD,
    FACE_YOLO_CONF_THRESHOLD,
)
from src.analytics import stats
from src.banner import C, cprint
from src.detectors.person import yolo_detect_person
from src.face import (
    load_face_detector,
    match_known_face,
    RecognitionCache,
)
from src.hair import hair_match_score
from src.run_config import RunConfig
from src.video import get_video_duration, stream_frames
from src.vlm import qwen_confirm_person, qwen_classify_gender, qwen_classify_male


def _compute_frame_plan(duration, frame_cfg):
    """
    Decide how many frames to sample and at what interval.

    Args:
        duration  : video length in seconds
        frame_cfg : dict with interval_seconds, min_frames, max_frames

    Returns:
        tuple: (num_frames, interval_seconds), or None if duration is invalid.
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


def _crop_person(frame_bgr, box, pad_top_pct=0.05):
    """
    Crop a YOLO person bounding box from a frame.

    Adds a small top pad because heads are often near or at the top
    edge of the YOLO box, which improves downstream face detection and
    gives mode 1/2 crops a bit of headroom for visual clarity.

    Args:
        frame_bgr    : BGR frame as a numpy array
        box          : YOLO bounding box as [x1, y1, x2, y2]
        pad_top_pct  : fraction of box height to pad the top

    Returns:
        numpy.ndarray (BGR crop), or None if the box is degenerate.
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


def _save_person_crop(pil_image, box, matches_dir, video_stem, frame_idx, conf,
                      quality=90, log=cprint):
    """
    Save the highest-confidence person crop from a frame as a JPEG.

    Used by modes 1 and 2 to log the human found by YOLO (and, in mode 1,
    confirmed by Qwen). The filename encodes the video, frame index, and
    YOLO confidence, mirroring the naming pattern mode 5 uses for its
    face and hair crops.

    Best-effort: any error is logged as a warning and does not abort
    the pipeline.

    Args:
        pil_image   : full frame as PIL Image (RGB)
        box         : [x1, y1, x2, y2] bounding box (numpy array)
        matches_dir : directory to save the crop into
        video_stem  : video filename without extension
        frame_idx   : 1-based frame index within the video
        conf        : YOLO confidence for this person detection
    """
    if matches_dir is None or box is None:
        return
    try:
        frame_bgr = np.array(pil_image)[:, :, ::-1]
        crop = _crop_person(frame_bgr, box)
        if crop is None:
            return
        matches_dir = Path(matches_dir)
        matches_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{video_stem}__f{frame_idx}__person__conf{conf:.2f}.jpg"
        rgb = crop[:, :, ::-1]
        Image.fromarray(rgb).save(str(matches_dir / fname), quality=quality)
        log(f"      Saved human crop: {fname}", C.DIM)
    except Exception as e:
        log(f"      WARN: could not save human crop: {e}", C.YELLOW)


# =============================================================================
# Per-video resource guard
# =============================================================================

def _release_memory_after_video(pipeline_fn):
    """
    Guarantee `_release_video_memory` runs once per video, in every mode.

    Each per-video function has several early returns ("target_found",
    "empty", decode failure, …), so a wrapper is safer than hand-adding a
    finally block to every body. The wrapper resolves `_release_video_memory`
    at call time, so its later definition in this module is fine.
    """
    @functools.wraps(pipeline_fn)
    def wrapper(video_path, *args, **kwargs):
        try:
            return pipeline_fn(video_path, *args, **kwargs)
        finally:
            run_config = kwargs.get("run_config")
            log = run_config.log if run_config is not None else cprint
            _release_video_memory(Path(video_path).name, log=log)
    return wrapper


# =============================================================================
# Mode 1 — Person detection (YOLO + Qwen)
# =============================================================================

@_release_memory_after_video
def check_video_person(video_path, yolo_model, matches_dir=None,
                       run_config=None):
    """
    Person mode: does this video contain any human?

    Two-stage: YOLO pre-filters frames, Qwen confirms on the first frame
    YOLO flags as containing a person.

    Short-circuits on the first Qwen "Yes". Uses FRAME_CONFIG_PERSON
    (1024px, 3s interval) — tuned so distant people are reliably detected.

    When Qwen confirms a person and matches_dir is provided, saves a
    crop of the highest-confidence person from that frame. The crop is
    saved at the frame's sampling resolution (1024px wide), so it is a
    "snippet" — enough to see who is in the footage, not full-resolution.

    Args:
        video_path  : path to the video file
        yolo_model  : loaded YOLO model (used only to gate Qwen calls)
        matches_dir : optional directory to save the human crop into.
                      If None, no crop is saved (mode behaves as before).
        run_config  : optional RunConfig for logging/preview/cancellation.

    Returns:
        True        — at least one frame confirmed a person
        False       — no frame produced a confirmed person
        None        — analysis failed (caller should keep the file)
        "cancelled" — stop was requested between frames
    """
    cfg = run_config or RunConfig()
    log = cfg.log

    duration = get_video_duration(video_path)
    plan = _compute_frame_plan(duration, FRAME_CONFIG_PERSON)
    if plan is None:
        log("    Could not determine video duration.", C.YELLOW)
        return None
    num_frames, interval = plan
    width = FRAME_CONFIG_PERSON["width"]

    log(f"    Duration {duration:.1f}s -> {num_frames} frames "
        f"(every {interval:.1f}s, {width}px wide, streamed)", C.DIM)

    frame_count = 0
    for frame_idx, jpeg_bytes in enumerate(
        stream_frames(video_path, num_frames, interval, width), 1
    ):
        if cfg.cancelled():
            log("    Cancelled before next frame.", C.YELLOW)
            return "cancelled"
        frame_count += 1
        stats.frames_extracted += 1
        tag = f"Frame {frame_idx}/{num_frames}"

        try:
            pil_image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        except Exception as e:
            log(f"    {tag}: decode error: {e}", C.RED)
            continue

        person_found, conf, yolo_elapsed, best_box = yolo_detect_person(
            pil_image, yolo_model
        )

        detections = []
        if person_found and best_box is not None:
            detections = [{"box": best_box, "conf": float(conf)}]
        cfg.emit_frame(pil_image, detections, tag)

        if not person_found:
            log(f"    {tag}: YOLO -> no person "
                f"({yolo_elapsed*1000:.0f} ms)", C.DIM)
            continue

        log(f"    {tag}: YOLO -> PERSON (conf {conf:.2f}, "
            f"{yolo_elapsed*1000:.0f} ms) -> Qwen...",
            C.BRIGHT_YELLOW, bold=True)

        result, qwen_elapsed = qwen_confirm_person(jpeg_bytes)

        if result is None:
            log(f"    {tag}: Qwen error, keeping file for safety.", C.YELLOW)
            return None

        if result:
            log(f"    {tag}: Qwen -> YES ({qwen_elapsed:.2f}s)",
                C.BRIGHT_GREEN, bold=True)

            if matches_dir is not None and best_box is not None:
                _save_person_crop(
                    pil_image, best_box, matches_dir,
                    Path(video_path).stem, frame_idx, conf,
                    quality=cfg.crop_quality, log=log,
                )

            return True

        log(f"    {tag}: Qwen -> NO ({qwen_elapsed:.2f}s)", C.BRIGHT_RED)

    if frame_count == 0:
        log("    No frames could be streamed.", C.YELLOW)
        return None
    return False


# =============================================================================
# Mode 2 — Person detection (YOLO only)
# =============================================================================

@_release_memory_after_video
def check_video_person_yolo(video_path, yolo_model, matches_dir=None,
                            run_config=None):
    """
    YOLO-only person mode: does this video contain any human?

    Identical to mode 1 except the Qwen confirmation stage is skipped
    entirely. No LM Studio dependency, ~60x faster per confirmed frame
    (YOLO ~40ms vs Qwen ~2.5s), but subject to YOLO's false positive
    rate — typically 5-15% on CCTV depending on shadows, reflections,
    pets, and vehicles in the frame.

    Short-circuits on the first frame with a YOLO person detection.
    When matches_dir is provided, saves a crop of that person using the
    same naming convention and destination scheme as mode 1.

    Args:
        video_path  : path to the video file
        yolo_model  : loaded YOLO model
        matches_dir : optional directory to save the human crop into.
                      If None, no crop is saved.
        run_config  : optional RunConfig for logging/preview/cancellation.

    Returns:
        True        — at least one frame had a YOLO person detection
        False       — no frame had any YOLO person detection
        None        — analysis failed (caller should keep the file)
        "cancelled" — stop was requested between frames
    """
    cfg = run_config or RunConfig()
    log = cfg.log

    duration = get_video_duration(video_path)
    plan = _compute_frame_plan(duration, FRAME_CONFIG_PERSON)
    if plan is None:
        log("    Could not determine video duration.", C.YELLOW)
        return None
    num_frames, interval = plan
    width = FRAME_CONFIG_PERSON["width"]

    log(f"    Duration {duration:.1f}s -> {num_frames} frames "
        f"(every {interval:.1f}s, {width}px wide, streamed)", C.DIM)

    frame_count = 0
    for frame_idx, jpeg_bytes in enumerate(
        stream_frames(video_path, num_frames, interval, width), 1
    ):
        if cfg.cancelled():
            log("    Cancelled before next frame.", C.YELLOW)
            return "cancelled"
        frame_count += 1
        stats.frames_extracted += 1
        tag = f"Frame {frame_idx}/{num_frames}"

        try:
            pil_image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        except Exception as e:
            log(f"    {tag}: decode error: {e}", C.RED)
            continue

        person_found, conf, yolo_elapsed, best_box = yolo_detect_person(
            pil_image, yolo_model
        )

        detections = []
        if person_found and best_box is not None:
            detections = [{"box": best_box, "conf": float(conf)}]
        cfg.emit_frame(pil_image, detections, tag)

        if not person_found:
            log(f"    {tag}: YOLO -> no person "
                f"({yolo_elapsed*1000:.0f} ms)", C.DIM)
            continue

        log(f"    {tag}: YOLO -> PERSON (conf {conf:.2f}, "
            f"{yolo_elapsed*1000:.0f} ms) -- keep, stop scanning",
            C.BRIGHT_GREEN, bold=True)

        if matches_dir is not None and best_box is not None:
            _save_person_crop(
                pil_image, best_box, matches_dir,
                Path(video_path).stem, frame_idx, conf,
                quality=cfg.crop_quality, log=log,
            )

        return True

    if frame_count == 0:
        log("    No frames could be streamed.", C.YELLOW)
        return None
    return False


# =============================================================================
# Modes 2 & 3 — Female / male detection (shared implementation)
# =============================================================================

@_release_memory_after_video
def _check_video_gender_impl(video_path, yolo_model, target, opposite,
                             classify_fn, run_config=None):
    """
    Shared implementation for female/male modes.

    Uses FRAME_CONFIG_GENDER (768px, 4s interval).

    Aggregation policy (any-target-wins):
      - Short-circuit the moment Qwen says `target`.
      - Never short-circuit on `opposite` — a later frame may reveal
        the target gender.
      - Any ambiguity keeps the file (fail-safe).

    Args:
        video_path   : path to the video file
        yolo_model   : loaded YOLO model
        target       : "female" or "male" — the gender we want to keep
        opposite     : the other gender
        classify_fn  : qwen_classify_gender or qwen_classify_male
        run_config   : optional RunConfig for logging/preview/cancellation.

    Returns:
        str or None — target | opposite | "empty" | None | "cancelled"
    """
    cfg = run_config or RunConfig()
    log = cfg.log

    duration = get_video_duration(video_path)
    plan = _compute_frame_plan(duration, FRAME_CONFIG_GENDER)
    if plan is None:
        log("    Could not determine video duration.", C.YELLOW)
        return None
    num_frames, interval = plan
    width = FRAME_CONFIG_GENDER["width"]

    log(f"    Duration {duration:.1f}s -> {num_frames} frames "
        f"(every {interval:.1f}s, {width}px wide, streamed)", C.DIM)

    frame_count = 0
    saw_opposite = False
    saw_ambiguous = False

    for frame_idx, jpeg_bytes in enumerate(
        stream_frames(video_path, num_frames, interval, width), 1
    ):
        if cfg.cancelled():
            log("    Cancelled before next frame.", C.YELLOW)
            return "cancelled"
        frame_count += 1
        stats.frames_extracted += 1
        tag = f"Frame {frame_idx}/{num_frames}"

        try:
            pil_image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        except Exception as e:
            log(f"    {tag}: decode error: {e}", C.RED)
            continue

        person_found, conf, yolo_elapsed, best_box = yolo_detect_person(
            pil_image, yolo_model
        )

        detections = []
        if person_found and best_box is not None:
            detections = [{"box": best_box, "conf": float(conf)}]
        cfg.emit_frame(pil_image, detections, tag)

        if not person_found:
            log(f"    {tag}: YOLO -> no person "
                f"({yolo_elapsed*1000:.0f} ms)", C.DIM)
            continue

        log(f"    {tag}: YOLO -> PERSON (conf {conf:.2f}, "
            f"{yolo_elapsed*1000:.0f} ms) -> Qwen...",
            C.BRIGHT_YELLOW, bold=True)

        label, qwen_elapsed = classify_fn(jpeg_bytes)

        if label is None:
            log(f"    {tag}: Qwen error -> frame ambiguous", C.YELLOW)
            saw_ambiguous = True
            continue

        if label.lower() == target:
            log(f"    {tag}: Qwen -> {label.upper()} ({qwen_elapsed:.2f}s) "
                f"-- keep, stop scanning", C.BRIGHT_GREEN, bold=True)
            return target

        if label.lower() == opposite:
            log(f"    {tag}: Qwen -> {label.upper()} ({qwen_elapsed:.2f}s) "
                f"-- keep scanning", C.CYAN)
            saw_opposite = True
        else:  # "None"
            log(f"    {tag}: Qwen -> AMBIGUOUS ({qwen_elapsed:.2f}s) "
                f"-- will keep for safety", C.YELLOW)
            saw_ambiguous = True

    if frame_count == 0:
        log("    No frames could be streamed.", C.YELLOW)
        return None
    if saw_ambiguous:
        return None
    if saw_opposite:
        return opposite
    return "empty"


def check_video_gender(video_path, yolo_model, run_config=None):
    """
    Female mode: does this video contain a female?

    Args:
        video_path : path to the video file
        yolo_model : loaded YOLO model
        run_config : optional RunConfig for logging/preview/cancellation.

    Returns:
        str or None — "female" (KEEP) | "male" | "empty" | None | "cancelled"
    """
    return _check_video_gender_impl(
        video_path, yolo_model, "female", "male", qwen_classify_gender,
        run_config=run_config,
    )


def check_video_male(video_path, yolo_model, run_config=None):
    """
    Male mode: does this video contain a male?

    Args:
        video_path : path to the video file
        yolo_model : loaded YOLO model
        run_config : optional RunConfig for logging/preview/cancellation.

    Returns:
        str or None — "male" (KEEP) | "female" | "empty" | None | "cancelled"
    """
    return _check_video_gender_impl(
        video_path, yolo_model, "male", "female", qwen_classify_male,
        run_config=run_config,
    )


# =============================================================================
# Mode 5 — Target match (face OR hair, flag-only, never deletes)
# =============================================================================

def _save_match_crop(crop_bgr, matches_dir, filename, label, quality=90,
                     log=cprint):
    """
    Save a BGR crop to matches_dir/<filename>. Best-effort; never raises.

    Args:
        crop_bgr    : numpy BGR array to save as JPEG
        matches_dir : destination directory (created if missing)
        filename    : JPEG filename
        label       : short string for warning messages ("face" / "hair")
    """
    if matches_dir is None or crop_bgr is None:
        return
    try:
        matches_dir = Path(matches_dir)
        matches_dir.mkdir(parents=True, exist_ok=True)
        rgb = crop_bgr[:, :, ::-1]
        Image.fromarray(rgb).save(str(matches_dir / filename), quality=quality)
    except Exception as e:
        log(f"      WARN: could not save {label} crop: {e}", C.YELLOW)


# VRAM diagnostics. The 59-video benchmark died silently around video 30;
# logging every 10th video turns that into a visible last-known-good point.
_VRAM_WARN_GB = 7.0
_VRAM_LOG_EVERY = 10
_videos_released = 0


def _log_vram(tag="", log=cprint):
    """Print allocated/reserved VRAM, and free CUDA blocks above the cap."""
    try:
        import torch
        if not torch.cuda.is_available():
            log(f"      VRAM {tag}: CUDA not available", C.DIM)
            return
        gb = 1024 ** 3
        allocated = torch.cuda.memory_allocated() / gb
        reserved = torch.cuda.memory_reserved() / gb
        log(f"      VRAM {tag}: allocated {allocated:.2f} GB | "
            f"reserved {reserved:.2f} GB", C.CYAN)
        if allocated > _VRAM_WARN_GB:
            log(f"      WARN: VRAM allocated {allocated:.2f} GB exceeds "
                f"{_VRAM_WARN_GB:.1f} GB - emptying CUDA cache",
                C.YELLOW, bold=True)
            torch.cuda.empty_cache()
    except Exception as e:
        log(f"      WARN: VRAM probe failed ({e})", C.DIM)


def reset_video_counters():
    """Restart the per-run VRAM log cadence (called at the start of a batch)."""
    global _videos_released
    _videos_released = 0


def _release_video_memory(label="", log=cprint):
    """
    Drop cached frame buffers and return GPU memory to the driver.

    Long batch runs accumulate Python objects (frames, crops, PIL images) and
    CUDA allocator blocks faster than the interpreter reclaims them. Calling
    this once per finished video keeps memory flat over hundreds of files.
    Every 10th video also prints allocated/reserved VRAM, so a run that dies
    silently leaves a trail showing where memory took off.
    Best-effort: a missing torch or a CPU-only build must never break a run.
    """
    global _videos_released

    _videos_released += 1
    if _videos_released % _VRAM_LOG_EVERY == 0:
        # Measured before the cleanup below, so this is the high-water mark.
        _log_vram(f"[video {_videos_released}] after {label or 'video'}",
                  log=log)

    try:
        gc.collect()
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception as e:
        if label:
            log(f"      WARN: GPU cache release skipped ({e})", C.DIM)


def _check_video_face_target_impl(video_path, yolo_model, face_db,
                                  face_detector=None, arcface_model=None,
                                  threshold=KNOWN_FACE_THRESHOLD,
                                  matches_dir=None,
                                  hair_signatures=None, hair_log=None,
                                  run_config=None):
    """
    Target mode: identify a known person by face, with hair-color fallback.

    YOLO detects people. YOLOv8-Face detects the largest face in each person
    crop. ArcFace embeds that face and compares it with every person in the
    known-faces database. Hair is only consulted when no known face matches.
    Qwen is not used.

    Returns:
        "target_found"      — known face above threshold
        "target_found_hair" — unknown face/no face, hair matches DB
        "no_target"         — person detected but nothing matched
        "empty"             — no person detected
        None                — analysis error (caller keeps the file)
        "cancelled"         — stop was requested between frames
    """
    cfg = run_config or RunConfig()
    log = cfg.log

    duration = get_video_duration(video_path)
    plan = _compute_frame_plan(duration, FRAME_CONFIG_FACE)
    if plan is None:
        log("    Could not determine video duration.", C.YELLOW)
        return None
    num_frames, interval = plan
    width = FRAME_CONFIG_FACE["width"]

    log(f"    Duration {duration:.1f}s -> {num_frames} frames "
           f"(every {interval:.1f}s, {width}px wide, streamed)", C.DIM)

    frame_count = 0
    persons_total = 0
    video_name = Path(video_path).name
    video_stem = Path(video_path).stem

    hair_match_frames = 0
    best_hair = None      # (frame_idx, person_idx, crop, fraction, name, hue)
    best_unknown = None   # (frame_idx, person_idx, crop, score)

    # Recognition throttling: YOLOv8-Face runs on every sampled frame, but
    # ArcFace is reused from this cache while the PERSON stays near the same
    # spot. Keying on the body box means a subject who turns away (face 0px)
    # still reuses their last identity. One cache per video keeps a clip from
    # inheriting identities from the previous one.
    face_cache = RecognitionCache()

    for frame_idx, jpeg_bytes in enumerate(
        stream_frames(video_path, num_frames, interval, width), 1
    ):
        if cfg.cancelled():
            log("    Cancelled before next frame.", C.YELLOW)
            return "cancelled"
        frame_count += 1
        stats.frames_extracted += 1
        tag = f"Frame {frame_idx}/{num_frames}"

        try:
            pil_image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        except Exception as e:
            log(f"    {tag}: decode error: {e}", C.RED)
            continue

        frame_bgr = np.array(pil_image)[:, :, ::-1]

        t0 = time.perf_counter()
        results = yolo_model(
            pil_image, conf=YOLO_CONF_THRESHOLD, verbose=False
        )[0]
        yolo_elapsed = time.perf_counter() - t0
        stats.yolo_frames += 1
        stats.yolo_time += yolo_elapsed

        if results.boxes is None or len(results.boxes) == 0:
            log(f"    {tag}: YOLO -> no person "
                f"({yolo_elapsed*1000:.0f} ms)", C.DIM)
            continue

        xyxy = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        person_boxes = xyxy[classes == 0]
        person_confs = confs[classes == 0]

        cfg.emit_frame(
            pil_image,
            [{"box": box, "conf": float(conf)}
             for box, conf in zip(person_boxes, person_confs)],
            tag,
        )

        if len(person_boxes) == 0:
            log(f"    {tag}: YOLO -> no person "
                f"({yolo_elapsed*1000:.0f} ms)", C.DIM)
            continue

        persons_total += len(person_boxes)
        log(f"    {tag}: YOLO -> {len(person_boxes)} person(s) "
            f"({yolo_elapsed*1000:.0f} ms) -> known-face matching...",
            C.BRIGHT_YELLOW, bold=True)

        frame_had_hair_match = False

        for person_idx, box in enumerate(person_boxes, 1):
            crop = _crop_person(frame_bgr, box)
            if crop is None:
                continue

            name, face_score, face_size = match_known_face(
                crop, face_db, face_detector, arcface_model, threshold,
                face_cache=face_cache, frame_idx=frame_idx,
                centroid_offset=(float(box[0]), float(box[1])),
            )
            if face_size > 0:
                stats.faces_detected += 1

            hair_info = {"fraction": 0.0, "hue": None, "qualifying_pixels": 0}
            best_hair_name = None
            if hair_signatures:
                for candidate_name, signature in hair_signatures.items():
                    candidate = hair_match_score(crop, signature)
                    if candidate["fraction"] > hair_info["fraction"]:
                        hair_info = candidate
                        best_hair_name = candidate_name

            hair_hue = hair_info["hue"]
            hair_frac = round(hair_info["fraction"], 4)
            hair_hue_str = round(hair_hue, 2) if hair_hue is not None else ""

            if best_hair_name is not None and hair_frac >= HAIR_MATCH_THRESHOLD:
                frame_had_hair_match = True
                if best_hair is None or hair_frac > best_hair[3]:
                    best_hair = (frame_idx, person_idx, crop.copy(),
                                 hair_frac, best_hair_name, hair_hue)

            row = {
                "video": video_name,
                "frame": frame_idx,
                "person": person_idx,
                "face_px": face_size,
                "face_score": round(face_score, 4) if face_size > 0 else "",
                # A cached identity can survive a 0px face; only label it
                # NoFace when we genuinely have no identity for this person.
                "identity": name if name != "Unknown" else ("NoFace" if face_size == 0 else "Unknown"),
                "hair_hue": hair_hue_str,
                "hair_frac": hair_frac,
                "matched": False,
                "match_type": "",
            }

            if name != "Unknown":
                stats.matches_found += 1
                log(f"      person {person_idx}: KNOWN FACE "
                    f"({name}, sim {face_score:.3f}, {face_size}px) "
                    f"-- keep, stop scanning",
                    C.BRIGHT_GREEN, bold=True)
                row["matched"] = True
                row["match_type"] = "known"
                if hair_log is not None:
                    hair_log.append(row)

                safe_name = "".join(
                    ch if ch.isalnum() or ch in "-_" else "_" for ch in name
                ).strip("_") or "person"
                _save_match_crop(
                    crop, matches_dir,
                    f"{video_stem}__f{frame_idx}__p{person_idx}"
                    f"__KNOWN_{safe_name}__sim{face_score:.3f}"
                    f"__{face_size}px.jpg",
                    label="known-face",
                    quality=cfg.crop_quality, log=log,
                )
                return "target_found"

            log(f"      person {person_idx}: UNKNOWN "
                f"(best sim {face_score:.3f}, face {face_size}px, "
                f"hair {hair_frac:.3f})",
                C.DIM)

            if best_unknown is None or face_score > best_unknown[3]:
                best_unknown = (frame_idx, person_idx, crop.copy(), face_score)
            if hair_log is not None:
                hair_log.append(row)

        if frame_had_hair_match:
            hair_match_frames += 1

    if frame_count == 0:
        log("    No frames could be streamed.", C.YELLOW)
        return None
    if persons_total == 0:
        return "empty"

    if (hair_signatures
            and hair_match_frames >= HAIR_MATCH_MIN_FRAMES
            and best_hair is not None):
        frame_idx, person_idx, crop, frac, hair_name, hue = best_hair
        stats.hair_matches_found += 1
        log(f"    HAIR MATCH in {hair_match_frames} frame(s) "
            f"against {hair_name} (threshold {HAIR_MATCH_MIN_FRAMES})",
            C.BRIGHT_CYAN, bold=True)
        _save_match_crop(
            crop, matches_dir,
            f"{video_stem}__f{frame_idx}__p{person_idx}"
            f"__HAIR_MATCH_sim{frac:.3f}__{hair_name}.jpg",
            label="hair",
            quality=cfg.crop_quality, log=log,
        )
        return "target_found_hair"

    if best_unknown is not None:
        frame_idx, person_idx, crop, score = best_unknown
        _save_match_crop(
            crop, matches_dir,
            f"{video_stem}__f{frame_idx}__p{person_idx}"
            f"__UNKNOWN_sim{score:.3f}.jpg",
            label="unknown",
            quality=cfg.crop_quality, log=log,
        )
    return "no_target"


@_release_memory_after_video
def check_video_face_target(video_path, yolo_model, face_db,
                            face_detector=None, arcface_model=None,
                            threshold=KNOWN_FACE_THRESHOLD, matches_dir=None,
                            hair_signatures=None, hair_log=None,
                            run_config=None):
    """
    Mode 5 entry point: known-face matching with hair-colour fallback.

    Thin wrapper around the frame loop; the decorator releases GPU/Python
    memory exactly once per video, including on the early "target_found"
    return.
    """
    return _check_video_face_target_impl(
        video_path, yolo_model, face_db,
        face_detector=face_detector,
        arcface_model=arcface_model,
        threshold=threshold,
        matches_dir=matches_dir,
        hair_signatures=hair_signatures,
        hair_log=hair_log,
        run_config=run_config,
    )


@_release_memory_after_video
def check_video_face_capture(video_path, yolo_model=None, matches_dir=None,
                             run_config=None):
    """
    Face Capture mode: harvest every face YOLOv8-Face can find.

    Unlike Mode 5 this does not care about people, identities or the known
    faces database. It samples frames with FRAME_CONFIG_FACE, runs the face
    detector on the whole frame, and writes each detected face as a JPEG so
    the crops can later be filed into targets/<person_name>/.

    Person YOLO is accepted for signature compatibility with the batch
    runner but is never invoked: a full-frame face sweep finds faces the
    person detector would crop out of view (e.g. faces at frame edges).

    Args:
        video_path  : source video
        yolo_model  : ignored (kept for the uniform pipeline_fn signature)
        matches_dir : destination directory for the face crops

    Returns:
        "faces_found" — at least one face crop was saved
        "empty"       — no face detected in any sampled frame
        None          — analysis error (caller keeps the file)
        "cancelled"   — stop was requested between frames
    """
    cfg = run_config or RunConfig()
    log = cfg.log

    duration = get_video_duration(video_path)
    plan = _compute_frame_plan(duration, FRAME_CONFIG_FACE)
    if plan is None:
        log("    Could not determine video duration.", C.YELLOW)
        return None
    num_frames, interval = plan
    width = FRAME_CONFIG_FACE["width"]

    log(f"    Duration {duration:.1f}s -> {num_frames} frames "
        f"(every {interval:.1f}s, {width}px wide, streamed)", C.DIM)

    try:
        face_model = load_face_detector()
    except Exception as e:
        log(f"    Face detector unavailable: {e}", C.RED)
        return None

    video_stem = Path(video_path).stem
    frame_count = 0
    faces_saved = 0

    for frame_idx, jpeg_bytes in enumerate(
        stream_frames(video_path, num_frames, interval, width), 1
    ):
        if cfg.cancelled():
            log("    Cancelled before next frame.", C.YELLOW)
            return "cancelled"
        frame_count += 1
        stats.frames_extracted += 1
        tag = f"Frame {frame_idx}/{num_frames}"

        try:
            pil_image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        except Exception as e:
            log(f"    {tag}: decode error: {e}", C.RED)
            continue

        frame_bgr = np.array(pil_image)[:, :, ::-1]

        try:
            t0 = time.perf_counter()
            try:
                results = face_model(
                    pil_image, conf=FACE_YOLO_CONF_THRESHOLD, verbose=False
                )[0]
            finally:
                # Mode F calls the detector directly, so this is the only
                # place its latency is recorded for the dashboard KPI.
                stats.face_yolo_time += (time.perf_counter() - t0)
                stats.face_yolo_frames += 1
        except Exception as e:
            log(f"    {tag}: face detection error: {e}", C.RED)
            continue

        if results.boxes is None or len(results.boxes) == 0:
            log(f"    {tag}: no face", C.DIM)
            continue

        boxes = results.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        cfg.emit_frame(
            pil_image,
            [{"box": box, "conf": float(conf)}
             for box, conf in zip(xyxy, confs)],
            tag,
        )

        h, w = frame_bgr.shape[:2]
        found_here = 0
        for box_idx, (box, conf) in enumerate(zip(xyxy, confs), 1):
            x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(x1 + 1, min(w, int(x2)))
            y2 = max(y1 + 1, min(h, int(y2)))
            crop = frame_bgr[y1:y2, x1:x2]
            if crop is None or crop.size == 0:
                continue

            _save_match_crop(
                crop, matches_dir,
                f"{video_stem}__f{frame_idx}__face{box_idx}"
                f"__conf{float(conf):.2f}.jpg",
                label="face",
                quality=cfg.crop_quality, log=log,
            )
            faces_saved += 1
            found_here += 1

        log(f"    {tag}: {found_here} face(s) saved", C.BRIGHT_CYAN)

    if frame_count == 0:
        log("    No frames could be streamed.", C.YELLOW)
        return None

    if faces_saved == 0:
        log("    No faces detected in any sampled frame.", C.DIM)
        return "empty"

    log(f"    Saved {faces_saved} face crop(s) for {video_stem}",
        C.BRIGHT_GREEN, bold=True)
    return "faces_found"


# =============================================================================
# Folder discovery
# =============================================================================

def find_videos(folder):
    """
    Return a sorted list of video files in the given folder.

    Matches both lowercase and uppercase extensions. Only scans the top
    level; does not recurse into subfolders.

    Args:
        folder : Path to the folder to scan

    Returns:
        list[Path]: sorted, de-duplicated list of matching files
    """
    videos = []
    for ext in VIDEO_EXTENSIONS:
        videos.extend(folder.glob(f"*{ext}"))
        videos.extend(folder.glob(f"*{ext.upper()}"))
    return sorted(set(videos))