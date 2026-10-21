"""
================================================================================
Central configuration for the CCTV human detection pipeline.
================================================================================

Every tunable value used by the pipeline lives in this file so you never
have to hunt through the code to change a setting. Import from this module:

    from config.settings import LM_STUDIO_MODEL, DELETE_FILES, MODEL_PATH

================================================================================
"""

from pathlib import Path


# =============================================================================
# LM STUDIO / QWEN (STAGE 2)
# =============================================================================
# The VLM confirmation stage. Runs only on frames YOLO has already flagged.

LM_STUDIO_MODEL = "qwen2.5-vl-7b-instruct"
LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"
LM_STUDIO_HEALTH_URL = "http://localhost:1234/v1/models"

# --- Person mode prompt ---
# Simple yes/no: is any human visible in this frame?
VLM_PROMPT_PERSON = (
    "CCTV frame. Person visible? "
    "Ignore animals, cars, shadows, branches. "
    "Yes or No only."
)
VLM_MAX_TOKENS_PERSON = 1

# --- Female mode prompt ---
# Asks specifically "is a woman visible?" so a mixed frame (man + woman)
# answers Female, which keeps the video under the any-female-wins policy.
VLM_PROMPT_GENDER = (
    "CCTV frame. Look for a woman or girl. "
    "Answer Female if ANY woman or girl is visible, "
    "even if men or boys are also present. "
    "Answer Male only if NO woman or girl is visible "
    "but at least one man or boy is. "
    "Answer None if no person is visible or the view is too unclear. "
    "One word only:"
)
VLM_MAX_TOKENS_GENDER = 3

# --- Male mode prompt ---
# Mirror of the female prompt. Asks specifically "is a man visible?" so a
# mixed frame (man + woman) answers Male, which keeps the video under the
# any-male-wins policy.
VLM_PROMPT_MALE = (
    "CCTV frame. Look for a man or boy. "
    "Answer Male if ANY man or boy is visible, "
    "even if women or girls are also present. "
    "Answer Female only if NO man or boy is visible "
    "but at least one woman or girl is. "
    "Answer None if no person is visible or the view is too unclear. "
    "One word only:"
)
VLM_MAX_TOKENS_MALE = 3

# Safety net in case the model tries to keep generating after the first token.
VLM_STOP = ["\n", ".", ","]


# =============================================================================
# YOLO (STAGE 1)
# =============================================================================
# The fast pre-filter. Runs on every extracted frame.

YOLO_MODEL_NAME = "yolov8n.pt"
PERSON_CLASS_ID = 0

# Minimum confidence for YOLO to flag a detection. Higher = fewer false
# positives at the cost of missing weak/distant detections.
YOLO_CONF_THRESHOLD = 0.5


# =============================================================================
# FRAME SAMPLING (PER-MODE)
# =============================================================================
# Different modes have different frame needs:
#
#   - Person mode: just needs to see "any human". A person is a person
#     at 512px, no matter how small the face. 7s intervals give good
#     temporal coverage with minimal Qwen cost.
#
#   - Gender modes: need to see faces clearly enough for the VLM to
#     classify gender. At 512px, faces are ~10px tall on typical CCTV
#     footage — too small for reliable classification. At 768px they're
#     ~15px — still marginal but meaningfully better. 1024px (~20px) is
#     better still, but the vision-token cost is 3.7x that of 512px for
#     maybe a small accuracy gain. 768px is the sweet spot.
#
# Each config is a dict with four keys:
#   interval_seconds : target gap between sampled frames
#   min_frames       : always sample at least this many
#   max_frames       : never sample more than this
#   width            : downscale width in pixels

FRAME_CONFIG_PERSON = {
    "interval_seconds": 7,
    "min_frames": 4,
    "max_frames": 12,
    "width": 512,
}

FRAME_CONFIG_GENDER = {
    "interval_seconds": 4,
    "min_frames": 8,
    "max_frames": 16,
    "width": 768,
}


# =============================================================================
# FILE HANDLING
# =============================================================================

VIDEO_EXTENSIONS = [".dav", ".mp4", ".avi", ".mkv", ".mov"]

# SAFETY SWITCH.
#   False -> report what would be deleted, but do not touch any files.
#   True  -> actually delete videos.
# Note: the interactive menu has its own session-only toggle that starts
# from this value on every fresh launch. See src/cli.py.
DELETE_FILES = False


# =============================================================================
# LOGGING
# =============================================================================

# Master switch for per-run log files. If True, every cprint() call is
# also written to a timestamped file in LOGS_DIR (ANSI codes stripped).
LOG_TO_FILE = True

# If True, also write a machine-readable JSON summary at the end of each
# run: video names, verdicts, timings, token usage.
LOG_JSON_SUMMARY = True


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
LOGS_DIR     = PROJECT_ROOT / "logs"


# =============================================================================
# MODEL PATH RESOLUTION
# =============================================================================

_MODEL_CANDIDATES = [
    PROJECT_ROOT / YOLO_MODEL_NAME,
    MODELS_DIR / YOLO_MODEL_NAME,
    PROJECT_ROOT.parent / "models" / YOLO_MODEL_NAME,
]

MODEL_PATH = next((p for p in _MODEL_CANDIDATES if p.exists()), None)