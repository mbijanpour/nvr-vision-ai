"""
================================================================================
Hair color logging primitives (Mode 5).
================================================================================

Records the hair color of each person crop so the user can sort a CSV by
similarity-to-target and manually review likely misses.

This module provides only the scoring primitives. Flagging behaviour is
defined in src/pipeline.py — specifically, check_video_face_target computes
a per-crop hair_frac and uses it for BOTH the CSV log and a video-level
"hair matched" tier. That tier is currently DISABLED via
HAIR_MATCH_THRESHOLD > 1.0 in config/settings.py. The CSV log continues
to work regardless.

Two functions:

  build_hair_signature(photo_paths)
      Extracts a target hair hue from the reference photos you already
      provide for face recognition. No separate configuration needed —
      the target's hair color is inferred from the photos.

  hair_match_score(person_crop_bgr, hair_signature)
      For a single YOLO person crop, computes the fraction of head-region
      pixels whose hue falls within HAIR_HUE_TOLERANCE of the target's
      hue. Returns a dict with fraction/hue/qualifying_pixels. No
      threshold is applied — the caller decides what to do with it.

If something goes wrong (no reference photos yield usable hair pixels,
or a person crop has no colored hair region), the score is 0.0 and the
pipeline keeps running exactly as it does today.
================================================================================
"""

import numpy as np
from pathlib import Path
from PIL import Image

from config.settings import (
    HAIR_HEAD_REGION_PCT,
    HAIR_REFERENCE_REGION_PCT,
    HAIR_HUE_TOLERANCE,
    HAIR_MIN_SATURATION,
    HAIR_MIN_VALUE,
)


def _pil_to_bgr(pil_image):
    """Convert a PIL RGB image to numpy BGR (OpenCV's convention)."""
    return np.array(pil_image.convert("RGB"))[:, :, ::-1]


def _crop_top(bgr, top_pct):
    """Return the top N% of an image, or None if the input is empty."""
    if bgr is None or bgr.size == 0:
        return None
    cutoff = max(1, int(bgr.shape[0] * top_pct))
    return bgr[:cutoff, :, :]


def _hue_pixels(hsv):
    """
    Return the array of hue values from pixels that pass the saturation
    and brightness filters (i.e., have a meaningful, reliable hue).

    Empty array if nothing qualifies (grey/white/black region).
    """
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = (s >= HAIR_MIN_SATURATION) & (v >= HAIR_MIN_VALUE)
    return h[mask]


def _circular_hue_distance(a, b, hue_range=180):
    """
    Circular distance on OpenCV's 0-179 hue scale. Hue wraps at 180, so
    |179 - 0| is actually 1, not 179.

    `a` is typically a 1-D array of hue values; `b` may be a scalar
    (the target hue) or an array of the same shape as `a`. Both are
    promoted to float32 arrays so scalar/array and array/array inputs
    both work without branching.
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    d = np.abs(a - b)
    return np.minimum(d, hue_range - d)


def build_hair_signature(photo_paths, verbose=True):
    """
    Extract a target hair hue from one or more reference photos.

    For each photo, take the top HAIR_REFERENCE_REGION_PCT of the image
    (head area in a headshot), compute the median hue of pixels with
    sufficient saturation and brightness. Average the medians across
    photos.

    Args:
        photo_paths : list of str or Path
        verbose     : print per-photo progress

    Returns:
        dict with keys:
            hue_center : float — average hue on OpenCV's 0-179 scale
            samples    : int   — number of photos contributing
            skipped    : list of (path, reason) tuples

        Returns None if no photo yielded usable hair pixels. The caller
        should treat None as "hair logging disabled for this run".
    """
    import cv2

    hue_values = []
    skipped = []

    for path in photo_paths:
        path_str = str(path)
        try:
            pil = Image.open(path).convert("RGB")
        except Exception as e:
            skipped.append((path_str, f"load error: {e}"))
            continue

        bgr = _pil_to_bgr(pil)
        head = _crop_top(bgr, HAIR_REFERENCE_REGION_PCT)
        if head is None:
            skipped.append((path_str, "empty image"))
            continue

        hsv = cv2.cvtColor(head, cv2.COLOR_BGR2HSV)
        hues = _hue_pixels(hsv)

        if hues.size < 50:
            skipped.append(
                (path_str, f"too few colored pixels ({hues.size})")
            )
            if verbose:
                print(f"  [skip] {Path(path_str).name}  "
                       f"(only {hues.size} qualifying pixels)")
            continue

        median_hue = float(np.median(hues))
        hue_values.append(median_hue)
        if verbose:
            print(f"  [ok]   {Path(path_str).name}  "
                   f"(hue {median_hue:.1f}, {hues.size} px)")

    if not hue_values:
        if verbose:
            print("  No reference photo yielded usable hair pixels.")
            print("  Hair logging will be disabled for this run.")
        return None

    return {
        "hue_center": float(np.median(hue_values)),  # median is outlier-robust
        "samples": len(hue_values),
        "skipped": skipped,
    }


def hair_match_score(person_crop_bgr, hair_signature):
    """
    Compute the fraction of head-region pixels in a person crop that fall
    within HAIR_HUE_TOLERANCE of the target's hair hue.

    Args:
        person_crop_bgr : numpy BGR array (a YOLO person crop)
        hair_signature  : dict from build_hair_signature(), or None

    Returns:
        dict with keys:
            fraction          : float 0.0-1.0 — matched pixels / qualifying
            hue               : float or None — dominant hue of this crop
            qualifying_pixels : int — total pixels that passed sat/val
        All fields default to 0/None if no usable pixels were found.
    """
    import cv2

    empty = {"fraction": 0.0, "hue": None, "qualifying_pixels": 0}

    if person_crop_bgr is None or person_crop_bgr.size == 0:
        return empty
    if hair_signature is None:
        return empty

    head = _crop_top(person_crop_bgr, HAIR_HEAD_REGION_PCT)
    if head is None:
        return empty

    hsv = cv2.cvtColor(head, cv2.COLOR_BGR2HSV)
    hues = _hue_pixels(hsv)

    if hues.size < 20:
        return empty

    target_hue = hair_signature["hue_center"]
    distances = _circular_hue_distance(hues, target_hue)
    matching = int((distances <= HAIR_HUE_TOLERANCE).sum())

    return {
        "fraction": float(matching) / float(hues.size),
        "hue": float(np.median(hues)),
        "qualifying_pixels": int(hues.size),
    }