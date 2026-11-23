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

# LM_STUDIO_MODEL = "qwen2.5-vl-7b-instruct"
LM_STUDIO_MODEL = "qwen2.5-vl-3b-instruct"
LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"
LM_STUDIO_HEALTH_URL = "http://localhost:1234/v1/models"

# Available vision-language models the user can switch between at runtime from
# the dashboard sidebar. LM_STUDIO_MODEL above remains the startup default; the
# selected model must be loaded in LM Studio's Local Server before a run.
VLM_MODEL_CHOICES = [
    "qwen2.5-vl-7b-instruct",
    "qwen2.5-vl-3b-instruct",
]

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

YOLO_MODEL_NAME = "yolov8m.pt"
PERSON_CLASS_ID = 0

# Minimum confidence for YOLO to flag a detection. Higher = fewer false
# positives at the cost of missing weak/distant detections.
YOLO_CONF_THRESHOLD = 0.35


# =============================================================================
# FRAME SAMPLING (PER-MODE)
# =============================================================================
# Different modes have different frame needs:
#
#   - Person mode: the question is "is any human visible?" — distant people
#     are reliably caught at 1024px, and 3s intervals give dense temporal
#     coverage. This is deliberately more expensive than the earlier
#     512px / 7s configuration (which missed distant people and short
#     appearances). The extra Qwen load in mode 1 is the accepted cost
#     of fewer false negatives.
#
#   - Gender modes: need to see faces clearly enough for the VLM to
#     classify gender. At 512px, faces are ~10px tall on typical CCTV
#     footage — too small for reliable classification. At 768px they're
#     ~15px — still marginal but meaningfully better. 1024px (~20px) is
#     better still, but the vision-token cost is 3.7x that of 512px for
#     maybe a small accuracy gain. 768px is the sweet spot here.
#
#   - Target mode: face recognition needs more resolution than the other
#     modes, but 1920px proved counter-productive: it doubled CPU cost per
#     frame and pushed the machine into thermal throttling, which made the
#     whole run slower than a 1280px pass. 1280px keeps enough pixels on a
#     distant face for ArcFace while staying inside the thermal budget.
#     Qwen is not used in this mode, so resolution only costs CPU time.
#
# Each config is a dict with four keys:
#   interval_seconds : target gap between sampled frames
#   min_frames       : always sample at least this many
#   max_frames       : never sample more than this
#   width            : downscale width in pixels

FRAME_CONFIG_PERSON = {
    "interval_seconds": 3,
    "min_frames": 4,
    "max_frames": 30,
    "width": 1024,
}

FRAME_CONFIG_GENDER = {
    "interval_seconds": 4,
    "min_frames": 8,
    "max_frames": 16,
    "width": 768,
}

FRAME_CONFIG_FACE = {
    "interval_seconds": 2,   # denser sampling: a face may only be visible briefly
    "min_frames": 8,
    "max_frames": 40,
    "width": 1920,           # more pixels on distant faces than the old 1280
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
# Mode 4 (target match) is flag-only and never deletes — this switch has
# no effect in that mode.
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

# Where the per-run .log and .json files live. Kept in their own subfolder
# so logs/ holds only three directories: last_folder/, matches/, run_logs/.
# See src/logging_setup.py.
RUN_LOGS_DIR = LOGS_DIR / "run_logs"

# =============================================================================
# MODEL PATH RESOLUTION
# =============================================================================

_MODEL_CANDIDATES = [
    PROJECT_ROOT / YOLO_MODEL_NAME,
    MODELS_DIR / YOLO_MODEL_NAME,
    PROJECT_ROOT.parent / "models" / YOLO_MODEL_NAME,
]

MODEL_PATH = next((p for p in _MODEL_CANDIDATES if p.exists()), None)


# =============================================================================
# FACE RECOGNITION (MODE 4)
# =============================================================================
# Used by src/face.py and the pipeline for Mode 4 face matching.

# Cosine similarity threshold for declaring a face match — this is the BASE
# threshold that applies to large, clear faces. For smaller faces, see the
# size-scaled threshold below.
#   0.6+  : very strict, few false positives, many missed matches
#   0.5   : balanced default
#   0.4   : permissive — recommended for CCTV footage
#   0.35  : very permissive — expect false positives
FACE_MATCH_THRESHOLD = 0.5

# --- Size-scaled threshold ---
# Small faces produce noisier ArcFace embeddings. A 25px face of the target
# might score only 0.40, while a 60px face of the same person scores 0.70.
# Using a fixed 0.5 threshold would miss all the small-face matches.
#
# This setting lowers the threshold linearly for faces below
# SCALE_THRESHOLD_FULL_PX, reaching FACE_MATCH_THRESHOLD - SCALE_THRESHOLD_RELIEF
# at MIN_FACE_SIZE_PX.
#
# Example with defaults (base=0.5, full=60, relief=0.15, min=25):
#   60px+ face -> 0.500 threshold (unchanged)
#   50px face  -> 0.457
#   40px face  -> 0.414
#   30px face  -> 0.371
#   25px face  -> 0.350
#
# Set SCALE_THRESHOLD_RELIEF = 0.0 to disable size scaling and use the base
# threshold for all face sizes (original behavior).
SCALE_THRESHOLD_FULL_PX = 60    # faces >= this use the base threshold
SCALE_THRESHOLD_RELIEF = 0.15   # max reduction for the smallest faces

# SCRFD face detection threshold (passed to FaceAnalysis.prepare()).
# Higher = fewer detections but less risk of "faces" in shadows.
FACE_DETECTION_THRESHOLD = 0.5

# SCRFD detection input size.
# 640x640  : fast, misses small faces (<30px)
# 1024x1024: ~2.5x slower, catches most small faces (20-40px) — recommended
# 1280x1280: ~4x slower, marginal gain over 1024
FACE_DET_SIZE = (1024, 1024)

# SCRFD detection size for REFERENCE PHOTOS. Hand-curated photos have
# larger, clearer faces, so the smaller 640 size is more reliable —
# empirical testing shows SCRFD at 1024 occasionally misses clear faces
# that 640 catches. References are embedded once per session, so this
# costs nothing in runtime.
REFERENCE_DET_SIZE = (640, 640)

# Minimum face short-edge size in pixels for a face to be considered
# usable. Below this, ArcFace accuracy degrades sharply. Faces smaller
# than this are still embedded and compared (using the minimum effective
# threshold), but their scores are less reliable.
MIN_FACE_SIZE_PX = 25


# =============================================================================
# HAIR COLOR MATCHING (MODE 4, SECONDARY FLAG + CSV LOGGING)
# =============================================================================
# Two features live in this section. Both are ACTIVE:
#
#   1. CSV logging: every person crop gets a row in hair_stats.csv
#      recording its hair hue and how much of its head region matches the
#      closest known hair signature. No decision is made from the CSV.
#
#   2. Tier-2 fallback flag: when the known-face tier does NOT match (no
#      face visible, or an unknown face), the crop's hair is compared
#      against every hair signature stored in logs/faces_db.pkl. If enough
#      frames in a video exceed HAIR_MATCH_THRESHOLD, the video is placed
#      in the "target_found_hair" bucket. This is a SEPARATE, lower-
#      confidence bucket from face matches.
#
# Both features run only in Mode 4. Both are flag-only; nothing is ever
# deleted based on hair.
#
# The threshold is generous because hair is a weak signal (warm-toned walls
# and clothing can match). The temporal vote (HAIR_MATCH_MIN_FRAMES) filters
# out single-frame noise. Expect ~10-15% false positives in the hair bucket;
# those are caught by manual review.

# --- Feature 1: CSV logging ---

# Master switch for hair logging and hair-based flagging.
# If False, Mode 4 behaves exactly as before (face only, no hair_stats.csv).
HAIR_LOG_ENABLED = True

# Head region = top N% of the YOLO person bounding box. 0.30 covers the
# hair of a standing person in a typical CCTV view.
HAIR_HEAD_REGION_PCT = 0.30

# Reference hair extraction: top N% of each reference photo. Reference
# photos are headshots or close-ups, so 0.15 almost always captures hair.
HAIR_REFERENCE_REGION_PCT = 0.15

# Hue tolerance in degrees on OpenCV's 0-179 scale. 25 = ~50° of the
# color wheel. Wider = looser match, more rows land high in the CSV and
# more videos get flagged. Narrower = tighter match, fewer false positives.
HAIR_HUE_TOLERANCE = 25

# Minimum saturation (0-255). Filters out grey/white pixels which have
# no meaningful hue.
HAIR_MIN_SATURATION = 60

# Minimum brightness (0-255). Filters out near-black shadow pixels
# where hue is unreliable.
HAIR_MIN_VALUE = 40

# How many top hair_frac candidates to print at the end of the run,
# in addition to the CSV. 0 = silent, only write the CSV.
HAIR_LOG_TOP_N = 10

# --- Feature 2: video-level hair flag ---

# Minimum fraction of head pixels that must fall within the target's hue
# band for a single crop to count as a hair match.
#
# hair_match_score() returns `fraction` as a ratio in [0.0, 1.0]: the share
# of qualifying head pixels that fall inside a known person's hue band.
# The value below keeps Tier 2 reachable. Any value > 1.0 disables the tier
# entirely (the check `hair_frac >= HAIR_MATCH_THRESHOLD` can never be True).
#
# TUNING: 0.95 was the historical value; 1.01 disables the tier entirely
# because `hair_frac >= HAIR_MATCH_THRESHOLD` can never be True. Hair proved
# too weak a signal on real footage (warm walls and clothing produced false
# positives), so the tier is off by default. Restore ~0.95 only if the face
# tier still misses and hair_stats.csv shows clean separation.
HAIR_MATCH_THRESHOLD = 1.01

# Temporal voting: require this many distinct frames with a hair match
# before the entire video is placed in the "hair matched" bucket.
# Suppresses single-frame noise (a blurry frame, a coincidental background).
HAIR_MATCH_MIN_FRAMES = 2


# =============================================================================
# NVR PLAYBACK (RECORDED CLIP DOWNLOADS)
# =============================================================================
# Downloaded .dav files and converted .mp4 files are kept here, separate from
# live alert images and batch-run evidence. The directory is created on import
# so the playback service can write to it without extra setup.
PLAYBACK_DIR = LOGS_DIR / "playback"
PLAYBACK_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# KNOWN FACES DATABASE
# =============================================================================
# YOLOv8-Face performs detection only; InsightFace ArcFace performs the
# embedding. Weights must be supplied locally; there is no silent download.
FACE_YOLO_MODEL_NAME = "yolov8m-face.pt"  # Default
FACE_YOLO_MODELS = ["yolov8n-face.pt", "yolov8m-face.pt", "yolov8l-face.pt"]
FACE_YOLO_CONF_THRESHOLD = 0.35

# Cosine similarity required to accept a known-face match. Embeddings are
# built from landmark-aligned face crops. 0.45 was too strict for distant,
# motion-blurred CCTV faces (only ~42% of clips matched), so the cut-off sits
# at 0.40 to trade a little precision for recall. Raising it reduces false
# positives; lowering it recovers more blurry faces.
KNOWN_FACE_THRESHOLD = 0.40

FACE_DB_PATH = LOGS_DIR / "faces_db.pkl"
FACE_EMBEDDING_SIZE = 112

# --- Latency controls --------------------------------------------------------
# Recognition throttling: YOLOv8-Face still runs on every sampled frame, but
# ArcFace is only invoked when the face is new or its cached identity expired.
# Reusing an identity for a few frames cuts ArcFace calls by roughly 80% with
# no measurable loss, because identity is stable over short temporal windows.
RECOGNITION_THROTTLE_FRAMES = 5   # max age (frames) of a cached identity
FACE_CACHE_DISTANCE_PX = 500      # max centroid movement to reuse an identity

# Optional TensorRT acceleration for YOLOv8-Face. The first run with this
# enabled exports a .engine file (5-10 minutes); afterwards it loads the engine.
USE_TENSORRT = False


def resolve_face_model_path(model_name=None):
    """
    Locate a YOLOv8-Face weights file on disk.

    The dashboard calls this when the operator picks a different face model,
    so the lookup has to happen at call time rather than once at import.
    Returns None when the weights are absent — callers must treat that as a
    configuration error and degrade gracefully instead of crashing.
    """
    name = model_name or FACE_YOLO_MODEL_NAME
    for candidate in (
        PROJECT_ROOT / name,
        MODELS_DIR / name,
        PROJECT_ROOT.parent / "models" / name,
    ):
        if candidate.exists():
            return candidate
    return None


FACE_YOLO_MODEL_PATH = resolve_face_model_path()                    