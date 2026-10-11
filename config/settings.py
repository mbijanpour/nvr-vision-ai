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

# The exact model ID as shown in LM Studio's server tab. Verify the current
# list with:  curl.exe http://localhost:1234/v1/models
LM_STUDIO_MODEL = "qwen2.5-vl-7b-instruct"

# Where LM Studio's OpenAI-compatible server is listening.
LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"
LM_STUDIO_HEALTH_URL = "http://localhost:1234/v1/models"

# Prompt sent to Qwen for each candidate frame. The "ignore" clause matters:
# it prevents false positives from non-human motion (pets, cars, shadows).
VLM_PROMPT = (
    "CCTV frame. Person visible? "
    "Ignore animals, cars, shadows, branches. "
    "Yes or No only."
)

# Cap the response to a single token. "Yes" and "No" are single tokens in
# Qwen's tokenizer, so this is safe and cuts generation time roughly in half.
VLM_MAX_TOKENS = 1

# Safety net in case the model tries to keep generating after the first token.
VLM_STOP = ["\n", ".", ","]


# =============================================================================
# YOLO (STAGE 1)
# =============================================================================
# The fast pre-filter. Runs on every extracted frame.

# Filename of the YOLOv8n weights. The actual file location is resolved
# dynamically below (see MODEL_PATH).
YOLO_MODEL_NAME = "yolov8n.pt"

# COCO dataset class ID for "person". Do not change.
PERSON_CLASS_ID = 0

# Minimum confidence for YOLO to flag a detection. Higher = fewer false
# positives at the cost of possibly missing weak or distant detections.
YOLO_CONF_THRESHOLD = 0.5


# =============================================================================
# FRAME SAMPLING
# =============================================================================
# The pipeline extracts a fixed interval between frames, clamped between
# MIN_FRAMES and MAX_FRAMES. Short clips get MIN_FRAMES, long clips get
# up to MAX_FRAMES, and clips in between scale with duration.

FRAME_INTERVAL_SECONDS = 7     # target seconds between frames
MIN_FRAMES = 4                 # always extract at least this many
MAX_FRAMES = 12                # never extract more than this

# Frames are downscaled to this width before being sent to either model.
# The VLM's vision encoder cost scales with pixel count, so 512px is
# roughly 4x faster than 1080p with no meaningful accuracy loss for CCTV.
FRAME_WIDTH = 512


# =============================================================================
# FILE HANDLING
# =============================================================================

# Extensions the pipeline will look for in the target folder.
# Case-insensitive matching is handled at scan time.
VIDEO_EXTENSIONS = [".dav", ".mp4", ".avi", ".mkv", ".mov"]

# SAFETY SWITCH.
#   False -> report what would be deleted, but do not touch any files.
#   True  -> actually delete videos where no human was detected.
#
# Leave this False until you have verified accuracy on multiple dry runs.
# Any analysis failure (LM Studio down, ffmpeg crash) keeps the file
# regardless of this setting.
DELETE_FILES = False


# =============================================================================
# PATHS
# =============================================================================
# Project layout is:
#
#   <project root>/
#   ├── config/settings.py     <- this file
#   ├── src/                   <- source code
#   ├── models/yolov8n.pt      <- model weights
#   └── logs/                  <- optional log output
#
# PROJECT_ROOT is the parent of the config folder.

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
LOGS_DIR     = PROJECT_ROOT / "logs"


# =============================================================================
# MODEL PATH RESOLUTION
# =============================================================================
# Ultralytics looks for the model file in the current working directory,
# which causes a re-download every time you run the script from a different
# folder. To avoid that, we resolve the model path here, once, at import time.
#
# We check three locations in order:
#   1. <project root>/yolov8n.pt
#   2. <project root>/models/yolov8n.pt
#   3. <project root>/../models/yolov8n.pt   (sibling models folder)
#
# The first match wins. If none exist, MODEL_PATH is None and callers should
# raise a clear error instead of silently re-downloading.

_MODEL_CANDIDATES = [
    PROJECT_ROOT / YOLO_MODEL_NAME,
    MODELS_DIR / YOLO_MODEL_NAME,
    PROJECT_ROOT.parent / "models" / YOLO_MODEL_NAME,
]

MODEL_PATH = next((p for p in _MODEL_CANDIDATES if p.exists()), None)