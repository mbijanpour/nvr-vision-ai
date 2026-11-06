"""
================================================================================
Two-stage pipeline per video + folder discovery.
================================================================================

Five modes:
  - check_video_person()      : returns True / False / None
                                (YOLO + Qwen confirmation; optionally saves
                                 a person crop per confirmed video)
  - check_video_person_yolo() : returns True / False / None
                                (YOLO only; no LM Studio; optionally saves
                                 a person crop per detected video)
  - check_video_gender()      : returns "female" / "male" / "empty" / None
  - check_video_male()        : returns "male" / "female" / "empty" / None
  - check_video_face_target() : returns one of:
        "target_found"      — face match (high confidence)
        "target_found_hair" — hair match only (medium confidence)
        "no_target"         — person detected, nothing matched
        "empty"             — no person detected
        None                — analysis error (caller keeps the file)

Each mode uses its own frame-sampling config from config/settings.py:
  - Person modes: FRAME_CONFIG_PERSON  (1024px, 3s interval)
  - Gender modes: FRAME_CONFIG_GENDER  (768px, 4s interval)
  - Target mode : FRAME_CONFIG_FACE    (1920px, 4s interval)

Mode 1 (YOLO + Qwen) optionally saves a snippet of the confirmed human
to a per-run directory under logs/person_matches/run_YYYYMMDD_HHMMSS/.

Mode 5 (YOLO only) optionally saves a snippet of the detected human to
logs/yolo_person_matches/run_YYYYMMDD_HHMMSS/. Same crop format and
naming as mode 1, different directory — so you can compare the two
side by side to see where YOLO alone disagrees with YOLO + Qwen.

Mode 4 does not use Qwen. It uses YOLO for person detection and
InsightFace for face recognition. LM Studio is not required.

Mode 4 has two-tier output:
  - Face match short-circuits — the moment a face crosses the size-scaled
    threshold, the video is flagged as "target_found" and scanning stops.
  - Hair match does NOT short-circuit — a hair signal alone is weaker, so
    we count how many frames have a hair match and only flag the whole
    video at the end if the count reaches HAIR_MATCH_MIN_FRAMES.
    NOTE: the hair tier is currently disabled via HAIR_MATCH_THRESHOLD > 1.0
    in config/settings.py. The code path exists but is unreachable. CSV
    logging (hair_stats.csv) continues to work independently.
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
    HAIR_MATCH_THRESHOLD,
    HAIR_MATCH_MIN_FRAMES,
)
from src.analytics import stats
from src.banner import C, cprint
from src.detectors.person import yolo_detect_person
from src.face import match_person, effective_threshold
from src.hair import hair_match_score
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
    gives mode 1/5 crops a bit of headroom for visual clarity.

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


def _save_person_crop(pil_image, box, matches_dir, video_stem, frame_idx, conf):
    """
    Save the highest-confidence person crop from a frame as a JPEG.

    Used by modes 1 and 5 to log the human found by YOLO (and, in mode 1,
    confirmed by Qwen). The filename encodes the video, frame index, and
    YOLO confidence, mirroring the naming pattern mode 4 uses for its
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
        Image.fromarray(rgb).save(str(matches_dir / fname), quality=90)
        cprint(f"      Saved human crop: {fname}", C.DIM)
    except Exception as e:
        cprint(f"      WARN: could not save human crop: {e}", C.YELLOW)


# =============================================================================
# Mode 1 — Person detection (YOLO + Qwen)
# =============================================================================

def check_video_person(video_path, yolo_model, matches_dir=None):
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

    Returns:
        True   — at least one frame confirmed a person
        False  — no frame produced a confirmed person
        None   — analysis failed (caller should keep the file)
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

        person_found, conf, yolo_elapsed, best_box = yolo_detect_person(
            pil_image, yolo_model
        )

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

            if matches_dir is not None and best_box is not None:
                _save_person_crop(
                    pil_image, best_box, matches_dir,
                    Path(video_path).stem, frame_idx, conf,
                )

            return True

        cprint(f"    {tag}: Qwen -> NO ({qwen_elapsed:.2f}s)", C.BRIGHT_RED)

    if frame_count == 0:
        cprint("    No frames could be streamed.", C.YELLOW)
        return None
    return False


# =============================================================================
# Mode 5 — Person detection (YOLO only)
# =============================================================================

def check_video_person_yolo(video_path, yolo_model, matches_dir=None):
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

    Returns:
        True   — at least one frame had a YOLO person detection
        False  — no frame had any YOLO person detection
        None   — analysis failed (caller should keep the file)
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

        person_found, conf, yolo_elapsed, best_box = yolo_detect_person(
            pil_image, yolo_model
        )

        if not person_found:
            cprint(f"    {tag}: YOLO -> no person "
                   f"({yolo_elapsed*1000:.0f} ms)", C.DIM)
            continue

        cprint(f"    {tag}: YOLO -> PERSON (conf {conf:.2f}, "
               f"{yolo_elapsed*1000:.0f} ms) -- keep, stop scanning",
               C.BRIGHT_GREEN, bold=True)

        if matches_dir is not None and best_box is not None:
            _save_person_crop(
                pil_image, best_box, matches_dir,
                Path(video_path).stem, frame_idx, conf,
            )

        return True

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

    Returns:
        str or None — target | opposite | "empty" | None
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

        # Fourth return value (best_box) is unused here — gender modes
        # don't save crops.
        person_found, conf, yolo_elapsed, _ = yolo_detect_person(
            pil_image, yolo_model
        )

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

    Args:
        video_path : path to the video file
        yolo_model : loaded YOLO model

    Returns:
        str or None — "female" (KEEP) | "male" | "empty" | None
    """
    return _check_video_gender_impl(
        video_path, yolo_model, "female", "male", qwen_classify_gender
    )


def check_video_male(video_path, yolo_model):
    """
    Male mode: does this video contain a male?

    Args:
        video_path : path to the video file
        yolo_model : loaded YOLO model

    Returns:
        str or None — "male" (KEEP) | "female" | "empty" | None
    """
    return _check_video_gender_impl(
        video_path, yolo_model, "male", "female", qwen_classify_male
    )


# =============================================================================
# Mode 4 — Target match (face OR hair, flag-only, never deletes)
# =============================================================================

def _save_match_crop(crop_bgr, matches_dir, filename, label):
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
        Image.fromarray(rgb).save(str(matches_dir / filename), quality=90)
    except Exception as e:
        cprint(f"      WARN: could not save {label} crop: {e}", C.YELLOW)


def check_video_face_target(video_path, yolo_model,
                            target_embedding, face_app,
                            threshold=0.5, matches_dir=None,
                            hair_signature=None, hair_log=None):
    """
    Target mode: does this video contain the target (face OR hair)?

    Uses YOLO for person detection, InsightFace for face recognition,
    and HSV hue analysis on head regions for hair color matching. Qwen
    is not used; LM Studio is not required.

    Aggregation policy (two tiers, face wins on ties):

      Face match (high confidence):
        - Short-circuits on the first face match.
        - Returns "target_found" immediately.
        - Saves the matching face crop to matches_dir.

      Hair match (medium confidence):
        - Does NOT short-circuit; the loop keeps running to look for
          a face match later.
        - A frame counts as "hair matched" if at least one person crop
          in that frame exceeds HAIR_MATCH_THRESHOLD.
        - At end of video, if hair_match_frames >= HAIR_MATCH_MIN_FRAMES,
          returns "target_found_hair".
        - Saves the highest hair_frac crop from the video to matches_dir
          (prefixed with "HAIR_" so it's easy to distinguish).
        - NOTE: this tier is currently DISABLED via HAIR_MATCH_THRESHOLD >
          1.0 in config/settings.py. The bookkeeping below still runs but
          hair_match_frames can never advance past 0.

      Hair logging (CSV, observation only):
        - If hair_log is a list, every person crop appends one row.
        - This is independent of the two tiers above; you get the CSV
          whether or not the video was flagged.

    Args:
        video_path      : path to the video file
        yolo_model      : loaded YOLO model
        target_embedding: averaged ArcFace embedding of the target
        face_app        : loaded InsightFace FaceAnalysis (footage model)
        threshold       : base ArcFace cosine threshold
        matches_dir     : folder to save matched crops (None = don't save)
        hair_signature  : dict from build_hair_signature(), or None
        hair_log        : list to append hair rows to, or None

    Returns:
        str or None:
            "target_found"      — face match (high confidence)
            "target_found_hair" — hair match only (medium confidence)
            "no_target"         — person detected, nothing matched
            "empty"             — no person detected in any frame
            None                — analysis error (caller keeps the file)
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
    video_name = Path(video_path).name
    video_stem = Path(video_path).stem

    # Hair-match tracking across the whole video.
    # `hair_match_frames` counts DISTINCT frames with at least one
    # qualifying hair match. `best_hair` remembers the strongest match
    # (by fraction) so we can save the most convincing crop.
    hair_match_frames = 0
    best_hair = None   # (frame_idx, person_idx, crop_bgr, fraction, hue)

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

        frame_had_hair_match = False

        for person_idx, box in enumerate(person_boxes, 1):
            crop = _crop_person(frame_bgr, box)
            if crop is None:
                continue

            # Face match (highest confidence — short-circuits).
            matched, method, score, face_size = match_person(
                crop, target_embedding, face_app, threshold
            )

            # Hair scoring — independent of face, runs on every crop.
            hair_info = {"fraction": 0.0, "hue": None, "qualifying_pixels": 0}
            if hair_signature is not None:
                hair_info = hair_match_score(crop, hair_signature)

            hair_hue = hair_info["hue"]
            hair_frac = round(hair_info["fraction"], 4)
            hair_hue_str = round(hair_hue, 2) if hair_hue is not None else ""

            # Update hair-match tracking if this crop crosses the threshold.
            if hair_signature is not None and hair_frac >= HAIR_MATCH_THRESHOLD:
                frame_had_hair_match = True
                if best_hair is None or hair_frac > best_hair[3]:
                    best_hair = (frame_idx, person_idx, crop.copy(),
                                 hair_frac, hair_hue)

            # --- No face detected in this crop ---
            if face_size == 0:
                cprint(f"      person {person_idx}: no face detected", C.DIM)

                if hair_log is not None:
                    hair_log.append({
                        "video": video_name,
                        "frame": frame_idx,
                        "person": person_idx,
                        "face_px": 0,
                        "face_score": "",
                        "hair_hue": hair_hue_str,
                        "hair_frac": hair_frac,
                        "matched": False,
                    })
                continue

            stats.faces_detected += 1
            eff = effective_threshold(threshold, face_size)

            # --- Face match — short-circuit, save, return ---
            if matched:
                stats.matches_found += 1
                cprint(f"      person {person_idx}: FACE MATCH "
                       f"(sim {score:.3f}, face {face_size}px, "
                       f"eff thresh {eff:.3f}) "
                       f"-- keep, stop scanning",
                       C.BRIGHT_GREEN, bold=True)

                if hair_log is not None:
                    hair_log.append({
                        "video": video_name,
                        "frame": frame_idx,
                        "person": person_idx,
                        "face_px": face_size,
                        "face_score": round(score, 4),
                        "hair_hue": hair_hue_str,
                        "hair_frac": hair_frac,
                        "matched": True,
                    })

                _save_match_crop(
                    crop, matches_dir,
                    f"{video_stem}__f{frame_idx}__p{person_idx}"
                    f"__FACE__sim{score:.3f}__{face_size}px.jpg",
                    label="face",
                )
                return "target_found"

            # --- No face match — keep scanning ---
            cprint(f"      person {person_idx}: no face match "
                   f"(sim {score:.3f}, face {face_size}px, "
                   f"eff thresh {eff:.3f})", C.DIM)

            if hair_log is not None:
                hair_log.append({
                    "video": video_name,
                    "frame": frame_idx,
                    "person": person_idx,
                    "face_px": face_size,
                    "face_score": round(score, 4),
                    "hair_hue": hair_hue_str,
                    "hair_frac": hair_frac,
                    "matched": False,
                })

        # Temporal vote: a frame counts once, regardless of how many
        # person crops inside it matched hair.
        if frame_had_hair_match:
            hair_match_frames += 1

    if frame_count == 0:
        cprint("    No frames could be streamed.", C.YELLOW)
        return None
    if persons_total == 0:
        return "empty"

    # --- End-of-video: did hair accumulate enough evidence? ---
    if (hair_signature is not None
            and hair_match_frames >= HAIR_MATCH_MIN_FRAMES
            and best_hair is not None):
        frame_idx, person_idx, crop, frac, hue = best_hair
        stats.hair_matches_found += 1
        cprint(f"    HAIR MATCH in {hair_match_frames} frame(s) "
               f"(threshold {HAIR_MATCH_MIN_FRAMES}) -- secondary flag",
               C.BRIGHT_CYAN, bold=True)

        hue_part = f"{int(hue)}" if hue is not None else "na"
        _save_match_crop(
            crop, matches_dir,
            f"{video_stem}__f{frame_idx}__p{person_idx}"
            f"__HAIR__frac{frac:.3f}__hue{hue_part}.jpg",
            label="hair",
        )
        return "target_found_hair"

    return "no_target"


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