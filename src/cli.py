"""
================================================================================
Entry point: interactive menu-driven CLI for the CCTV pipeline.

Run:
    python -m src.cli

Modes:
  1. Person detection    — keep videos containing any human
                           (YOLO + Qwen confirmation; saves a crop of
                            each confirmed human to
                            logs/person_matches/run_YYYYMMDD_HHMMSS/)
  2. Female detection    — keep videos containing a female
  3. Male detection      — keep videos containing a male
  4. Target match        — flag videos containing a specific person
                           by FACE (high confidence) or by HAIR (medium
                           confidence). Flag only — never deletes.
  5. Person detection (YOLO only)
                         — keep videos containing any human, no LM
                           Studio required. Faster than mode 1 but
                           subject to YOLO false positives. Saves a
                           crop of each detected human to
                           logs/yolo_person_matches/run_YYYYMMDD_HHMMSS/

Startup only verifies the YOLO model file exists and prints the menu.
Expensive resources are loaded lazily, on first use:

  - LM Studio / Qwen   : checked when a mode with needs_qwen=True is selected.
                          Re-checked on the next attempt after a failure.
  - YOLO model         : loaded when any mode is selected. Cached after
                          first load.
  - InsightFace models : loaded only in Mode 4, one for reference photos
                          and one for footage crops (different det_sizes).

Modes 1 and 5 save human crops to logs/person_matches/run_*/ and
logs/yolo_person_matches/run_*/ respectively — the different
subdirectories let you compare Qwen-confirmed vs YOLO-only detections
side by side. Mode 4 saves face/hair crops to logs/matches/run_*/ and
is the only mode that writes hair_stats.csv or has two confidence tiers.

The folder path is always prompted after the mode (and target photos, for
mode 4) is selected. No path is accepted at the command line.
================================================================================
"""

# ---- Ensure project root is on sys.path -----------------------------------
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
# ---------------------------------------------------------------------------

import csv
import os
import time
from datetime import datetime

from config.settings import (
    LM_STUDIO_MODEL,
    YOLO_CONF_THRESHOLD,
    DELETE_FILES,
    MODEL_PATH,
    LOGS_DIR,
    FRAME_CONFIG_PERSON,
    FRAME_CONFIG_GENDER,
    FRAME_CONFIG_FACE,
    FACE_MATCH_THRESHOLD,
    HAIR_LOG_ENABLED,
    HAIR_LOG_TOP_N,
)
from src.analytics import stats
from src.banner import C, cprint, section_header, print_banner
from src.logging_setup import init_logging, write_json_summary, close_logging
from src.pipeline import (
    check_video_person,
    check_video_person_yolo,
    check_video_gender,
    check_video_male,
    check_video_face_target,
    find_videos,
)
from src.hair import build_hair_signature
from src.vlm import check_lm_studio


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# =============================================================================
# Module-level state (all lazy caches)
# =============================================================================

# Delete mode is SESSION-ONLY. It never persists to disk. Every fresh
# start begins in dry-run, no matter what happened in the previous session.
_delete_mode = DELETE_FILES

# LM Studio status. None = not checked yet; True = confirmed working;
# False = last check failed (re-checked on next mode that needs it).
_lm_studio_ok = None

# Cached models, loaded on first use and kept for the rest of the session.
_yolo_model_cache = None          # YOLO — used by every mode
_face_app_cache = None            # InsightFace footage model (mode 4)
_face_app_ref_cache = None        # InsightFace reference model (mode 4)


# =============================================================================
# Lazy model loaders
# =============================================================================

def _get_yolo_model():
    """
    Return the shared YOLO model, loading it on first use and caching it
    for the rest of the session.        m1, m2, m3, m4 = st.columns(4)

    Every mode needs YOLO, so this is called from the main loop after the
    mode's other preconditions (LM Studio for modes 1-3) have been checked.
    Doing it in this order means a failed LM Studio check leaves YOLO
    unloaded — no wasted GPU memory or startup time.

    Returns:
        YOLO model, or None if MODEL_PATH was not resolved at startup
        (which would already have caused an early exit).
    """
    global _yolo_model_cache
    if _yolo_model_cache is not None:
        return _yolo_model_cache
    if MODEL_PATH is None:
        return None

    cprint(f"[+] Loading YOLO model from: {MODEL_PATH}", C.GREEN)
    from ultralytics import YOLO
    _yolo_model_cache = YOLO(str(MODEL_PATH))
    return _yolo_model_cache


def _get_face_app():
    """
    Return the FOOTAGE face model (det_size=FACE_DET_SIZE), loading it
    on first use and caching it for the rest of the session.

    Used for detecting faces inside YOLO person crops. Larger det_size
    catches small faces (20-40px) in CCTV footage.

    Returns:
        FaceAnalysis instance
    """
    global _face_app_cache
    if _face_app_cache is None:
        from src.face import load_face_model
        from config.settings import FACE_DET_SIZE
        cprint("Loading InsightFace (footage model, det_size="
               f"{FACE_DET_SIZE[0]})...", C.CYAN)
        _face_app_cache = load_face_model(det_size=FACE_DET_SIZE)
    return _face_app_cache


def _get_face_app_for_references():
    """
    Return the REFERENCE face model (det_size=REFERENCE_DET_SIZE), loading
    it on first use and caching it for the rest of the session.

    Used only for embedding reference photos. Smaller det_size because
    empirical testing shows SCRFD at 1024 occasionally misses clear faces
    that 640 reliably catches — and dropping a valid reference photo
    weakens the target embedding.

    Returns:
        FaceAnalysis instance
    """
    global _face_app_ref_cache
    if _face_app_ref_cache is None:
        from src.face import load_face_model
        from config.settings import REFERENCE_DET_SIZE
        cprint("Loading InsightFace (reference model, det_size="
               f"{REFERENCE_DET_SIZE[0]})...", C.CYAN)
        _face_app_ref_cache = load_face_model(det_size=REFERENCE_DET_SIZE)
    return _face_app_ref_cache


# =============================================================================
# LM Studio lazy check
# =============================================================================

def _try_check_lm_studio():
    """
    Attempt the LM Studio preflight. Never calls sys.exit().

    Returns:
        bool: True if the preflight passed, False otherwise
    """
    try:
        check_lm_studio()
        return True
    except SystemExit:
        return False


def _ensure_lm_studio():
    """
    Ensure LM Studio is available for the current session.

    Caches the result. A failure is re-checked on the next mode that needs
    Qwen, so the user can start the server and try again without restarting.

    Returns:
        bool: True if LM Studio is available
    """
    global _lm_studio_ok
    if _lm_studio_ok is True:
        return True
    _lm_studio_ok = _try_check_lm_studio()
    return _lm_studio_ok


# =============================================================================
# Classification helpers (map a pipeline result to a bucket)
# =============================================================================

def _classify_person(result):
    """Person mode: True=keep, False=delete, None=failed."""
    if result is True:
        return ("kept", False)
    if result is False:
        return ("deleted", True)
    return ("failed", False)


def _classify_female(result):
    """Female mode: female=keep, male/empty=delete, None=failed."""
    if result == "female":
        return ("kept", False)
    if result == "male":
        return ("deleted_male", True)
    if result == "empty":
        return ("deleted_empty", True)
    return ("failed", False)


def _classify_male(result):
    """Male mode: male=keep, female/empty=delete, None=failed."""
    if result == "male":
        return ("kept", False)
    if result == "female":
        return ("deleted_female", True)
    if result == "empty":
        return ("deleted_empty", True)
    return ("failed", False)


def _classify_target(result):
    """
    Target mode is FLAG-ONLY with two confidence tiers.

    Every branch returns is_delete=False. Even if the session delete
    toggle is ON, mode 4 will never delete a file.

    Buckets:
        target_found       -> "matched"       (face, high confidence)
        target_found_hair  -> "matched_hair"  (hair only, medium confidence)
        no_target          -> "no_match"
        empty              -> "empty"
        None               -> "failed"
    """
    if result == "target_found":
        return ("matched", False)
    if result == "target_found_hair":
        return ("matched_hair", False)
    if result == "no_target":
        return ("no_match", False)
    if result == "empty":
        return ("empty", False)
    return ("failed", False)


def _print_person_result(result, bucket, is_delete):
    if result is True:
        cprint("  RESULT: HUMAN CONFIRMED -> KEEP", C.BRIGHT_GREEN, bold=True)
    elif result is False:
        cprint("  RESULT: NO HUMAN -> DELETE CANDIDATE",
               C.BRIGHT_RED, bold=True)
    else:
        cprint("  RESULT: Analysis failed -> KEEPING for safety",
               C.YELLOW, bold=True)


def _print_person_yolo_result(result, bucket, is_delete):
    """
    Print helper for mode 5 (YOLO-only person detection).

    Nearly identical to _print_person_result but the success message
    says "DETECTED" instead of "CONFIRMED" — there's no Qwen second
    opinion in this mode, so it's honest about the evidence level.
    """
    if result is True:
        cprint("  RESULT: HUMAN DETECTED (YOLO) -> KEEP",
               C.BRIGHT_GREEN, bold=True)
    elif result is False:
        cprint("  RESULT: NO HUMAN -> DELETE CANDIDATE",
               C.BRIGHT_RED, bold=True)
    else:
        cprint("  RESULT: Analysis failed -> KEEPING for safety",
               C.YELLOW, bold=True)


def _print_female_result(result, bucket, is_delete):
    if result == "female":
        cprint("  RESULT: FEMALE CONFIRMED -> KEEP",
               C.BRIGHT_GREEN, bold=True)
    elif result == "male":
        cprint("  RESULT: MALE ONLY -> DELETE CANDIDATE",
               C.BRIGHT_RED, bold=True)
    elif result == "empty":
        cprint("  RESULT: NO PERSON -> DELETE CANDIDATE",
               C.BRIGHT_RED, bold=True)
    else:
        cprint("  RESULT: Analysis failed / ambiguous -> KEEPING for safety",
               C.YELLOW, bold=True)


def _print_male_result(result, bucket, is_delete):
    if result == "male":
        cprint("  RESULT: MALE CONFIRMED -> KEEP",
               C.BRIGHT_GREEN, bold=True)
    elif result == "female":
        cprint("  RESULT: FEMALE ONLY -> DELETE CANDIDATE",
               C.BRIGHT_RED, bold=True)
    elif result == "empty":
        cprint("  RESULT: NO PERSON -> DELETE CANDIDATE",
               C.BRIGHT_RED, bold=True)
    else:
        cprint("  RESULT: Analysis failed / ambiguous -> KEEPING for safety",
               C.YELLOW, bold=True)


def _print_target_result(result, bucket, is_delete):
    if result == "target_found":
        cprint("  RESULT: FACE MATCH -> FLAGGED (high confidence)",
               C.BRIGHT_GREEN, bold=True)
    elif result == "target_found_hair":
        cprint("  RESULT: HAIR MATCH -> FLAGGED (verify by eye)",
               C.BRIGHT_CYAN, bold=True)
    elif result == "no_target":
        cprint("  RESULT: No target match in this video.", C.CYAN)
    elif result == "empty":
        cprint("  RESULT: No person detected.", C.YELLOW)
    else:
        cprint("  RESULT: Analysis failed.", C.YELLOW)


# =============================================================================
# Mode registry
# =============================================================================
# To add a new mode later, add one entry here. The flags control
# menu behaviour and which preconditions are checked before running:
#   needs_qwen     : mode requires LM Studio (modes 1-3)
#   needs_target   : mode requires target reference photos (mode 4)
#   needs_crop_dir : mode saves crops to logs/<crop_dir_slug>/run_*/ (modes 1, 5)
#   crop_dir_slug  : subdirectory name under logs/ (used with needs_crop_dir)

MODES = {
    "1": {
        "name": "Person detection",
        "description": "Keep clips containing any human. Delete empty clips. "
                       "Saves a crop of each confirmed human.",
        "pipeline_fn": check_video_person,
        "classify_fn": _classify_person,
        "print_result": _print_person_result,
        "frame_config": FRAME_CONFIG_PERSON,
        "needs_qwen": True,
        "needs_target": False,
        "needs_crop_dir": True,
        "crop_dir_slug": "person_matches",
    },
    "2": {
        "name": "Female detection",
        "description": "Keep clips containing a female. Delete male-only and empty.",
        "pipeline_fn": check_video_gender,
        "classify_fn": _classify_female,
        "print_result": _print_female_result,
        "frame_config": FRAME_CONFIG_GENDER,
        "needs_qwen": True,
        "needs_target": False,
    },
    "3": {
        "name": "Male detection",
        "description": "Keep clips containing a male. Delete female-only and empty.",
        "pipeline_fn": check_video_male,
        "classify_fn": _classify_male,
        "print_result": _print_male_result,
        "frame_config": FRAME_CONFIG_GENDER,
        "needs_qwen": True,
        "needs_target": False,
    },
    "4": {
        "name": "Target match (face + hair)",
        "description": "Flag clips containing a specific person — by face "
                       "(high conf) or hair (medium conf). Flag only.",
        "pipeline_fn": check_video_face_target,
        "classify_fn": _classify_target,
        "print_result": _print_target_result,
        "frame_config": FRAME_CONFIG_FACE,
        "needs_qwen": False,
        "needs_target": True,
    },
    "5": {
        "name": "Person detection (YOLO only)",
        "description": "Keep clips containing any human. No LM Studio "
                       "required. Faster than mode 1 but subject to "
                       "YOLO false positives. Saves a crop of each "
                       "detected human.",
        "pipeline_fn": check_video_person_yolo,
        "classify_fn": _classify_person,
        "print_result": _print_person_yolo_result,
        "frame_config": FRAME_CONFIG_PERSON,
        "needs_qwen": False,
        "needs_target": False,
        "needs_crop_dir": True,
        "crop_dir_slug": "yolo_person_matches",
    },
}


# =============================================================================
# Folder memory (small text file under logs/last_folder/)
# =============================================================================

_LAST_FOLDER_DIR = LOGS_DIR / "last_folder"
_LAST_FOLDER_FILE = _LAST_FOLDER_DIR / ".last_folder"


def _load_last_folder():
    """Return the last-used folder path, or "" if none remembered."""
    try:
        return _LAST_FOLDER_FILE.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _save_last_folder(path):
    """Persist the last-used folder path. Best-effort; never raises."""
    try:
        _LAST_FOLDER_DIR.mkdir(parents=True, exist_ok=True)
        _LAST_FOLDER_FILE.write_text(path, encoding="utf-8")
    except Exception:
        pass


# =============================================================================
# Menu
# =============================================================================

def _show_menu():
    """Print the menu and return the user's raw input (lowercased, stripped)."""
    print()
    section_header("MAIN MENU")

    delete_color = C.BRIGHT_RED if _delete_mode else C.BRIGHT_GREEN
    if _delete_mode:
        delete_str = "ON  (WILL DELETE — modes 1, 2, 3, 5 only)"
    else:
        delete_str = "OFF (dry run)"
    cprint(f"  Delete mode : {delete_str}", delete_color, bold=True)

    if _lm_studio_ok is True:
        cprint(f"  Qwen model  : {LM_STUDIO_MODEL} (available)", C.MAGENTA)
    elif _lm_studio_ok is False:
        cprint(f"  Qwen model  : {LM_STUDIO_MODEL} (unavailable)", C.YELLOW)
    else:
        cprint(f"  Qwen model  : {LM_STUDIO_MODEL}", C.DIM)

    yolo_status = "loaded" if _yolo_model_cache is not None else "not loaded"
    cprint(f"  YOLO model  : "
           f"{MODEL_PATH.name if MODEL_PATH else 'NOT FOUND'} "
           f"({yolo_status})", C.BLUE)
    print()

    cprint("  Modes:", C.BRIGHT_WHITE, bold=True)
    for key, mode in MODES.items():
        cfg = mode["frame_config"]
        cprint(f"  [{key}] {mode['name']}", C.WHITE)
        cprint(f"        {mode['description']}", C.DIM)
        cprint(f"        {cfg['width']}px, every {cfg['interval_seconds']}s, "
               f"{cfg['min_frames']}-{cfg['max_frames']} frames", C.DIM)

    print()
    cprint("  [d] Toggle delete mode (does not affect mode 4 — flag-only)",
           C.WHITE)
    cprint("  [q] Quit", C.WHITE)
    print()

    try:
        return input("  Select: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "q"


def _prompt_folder():
    """
    Ask for a folder, offering the last-used one as a default.

    Returns:
        str: the chosen path, or None if the user wants to go back.
    """
    default = _load_last_folder()

    while True:
        prompt_text = "  Folder path"
        if default:
            prompt_text += f" [{default}]"
        prompt_text += " (or 'q' to go back): "
        try:
            raw = input(prompt_text).strip()
        except (EOFError, KeyboardInterrupt):
            return None

        if raw.lower() == "q":
            return None

        path = raw or default
        if not path:
            cprint("  Enter a folder path, or 'q' to go back.", C.YELLOW)
            continue

        p = Path(path)
        if not p.is_dir():
            cprint(f"  ERROR: '{path}' is not a folder.", C.RED)
            default = path
            continue

        _save_last_folder(str(p))
        return str(p)


def _prompt_target_photos():
    """
    Prompt for target reference photos (mode 4 only).

    Accepts a folder path, a single image file, or multiple image paths
    separated by ';'.

    Returns:
        list[Path] of image files, or None if the user cancels.
    """
    print()
    section_header("TARGET REFERENCE PHOTOS")
    cprint("  Provide 3-7 clear photos of the target person.", C.WHITE)
    cprint("  - Point to a FOLDER (all images inside are used), or", C.DIM)
    cprint("  - A single image file, or", C.DIM)
    cprint("  - Multiple image paths separated by ';'", C.DIM)
    print()

    try:
        raw = input("  Target path (or 'q' to go back): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None

    if not raw or raw.lower() == "q":
        return None

    paths = []
    for piece in raw.split(";"):
        p = Path(piece.strip())
        if p.is_dir():
            for ext in IMAGE_EXTS:
                paths.extend(p.glob(f"*{ext}"))
                paths.extend(p.glob(f"*{ext.upper()}"))
        elif p.is_file():
            paths.append(p)
        else:
            cprint(f"  WARN: path not found: {p}", C.YELLOW)

    paths = sorted(set(paths))
    if not paths:
        cprint("  ERROR: no image files found in the given path.", C.RED)
        return None

    return paths


# =============================================================================
# Context builders (one per mode family)
# =============================================================================

def _build_crop_context(mode):
    """
    Build a context dict for modes that save crops but don't need target
    reference photos (modes 1 and 5).

    Creates a per-run directory under logs/<crop_dir_slug>/run_YYYYMMDD_HHMMSS/
    and returns {"matches_dir": <path>} so the pipeline function can save
    crops into it. Mirrors the per-run directory scheme mode 4 uses under
    logs/matches/.

    Args:
        mode : mode dict from MODES (must have "crop_dir_slug")

    Returns:
        dict: context to splat as **kwargs into the pipeline function
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = mode.get("crop_dir_slug", "crops")
    matches_dir = LOGS_DIR / slug / f"run_{ts}"
    matches_dir.mkdir(parents=True, exist_ok=True)
    cprint(f"\nHuman crops will be saved to: {matches_dir}", C.CYAN)
    return {"matches_dir": matches_dir}


def _build_target_context(photo_paths):
    """
    Load target photos, build the averaged target embedding, and return
    the context dict passed as **kwargs to check_video_face_target().

    Also builds a hair signature (if HAIR_LOG_ENABLED) and initializes an
    empty hair_log list for the pipeline to populate.

    Args:
        photo_paths : list of Path to reference photos

    Returns:
        dict on success, or None if the embedding could not be built.
    """
    from src.face import load_target_embedding

    reference_app = _get_face_app_for_references()
    footage_app = _get_face_app()

    print()
    section_header("BUILDING TARGET EMBEDDING")
    cprint(f"Loading {len(photo_paths)} reference photo(s)...", C.WHITE)

    try:
        target_emb, diag = load_target_embedding(
            photo_paths, reference_app, verbose=True
        )
    except ValueError as e:
        cprint(f"ERROR: {e}", C.BRIGHT_RED)
        return None

    print()
    cprint(f"Loaded {diag['loaded']} of {len(photo_paths)} photos", C.WHITE)
    for path_str, sim, size in diag["per_photo"]:
        flag = "  " if sim >= 0.5 else "! "
        color = C.GREEN if sim >= 0.5 else C.YELLOW
        cprint(f"  {flag}{Path(path_str).name:<30} sim={sim:.3f}  "
               f"face={size}px", color)

    if diag["skipped"]:
        cprint(f"\nSkipped {len(diag['skipped'])} photo(s):", C.YELLOW)
        for path_str, reason in diag["skipped"]:
            cprint(f"  - {Path(path_str).name}: {reason}", C.YELLOW)

    print()
    pairwise = diag["avg_pairwise"]
    if pairwise >= 0.6:
        cprint(f"Avg pairwise similarity: {pairwise:.3f}  (good)",
               C.BRIGHT_GREEN, bold=True)
    elif pairwise >= 0.4:
        cprint(f"Avg pairwise similarity: {pairwise:.3f}  (marginal — "
               f"photos vary a lot)", C.BRIGHT_YELLOW, bold=True)
    else:
        cprint(f"Avg pairwise similarity: {pairwise:.3f}  (WARNING — "
               f"photos may be inconsistent)", C.BRIGHT_RED, bold=True)
        cprint("  Consider replacing the low-similarity photos.",
               C.YELLOW)

    # Per-run matches folder for visual verification of matches.
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    matches_dir = LOGS_DIR / "matches" / f"run_{ts}"
    matches_dir.mkdir(parents=True, exist_ok=True)
    cprint(f"\nMatch crops will be saved to: {matches_dir}", C.CYAN)

    # Hair signature (logging + secondary flag).
    hair_signature = None
    hair_log = None
    if HAIR_LOG_ENABLED:
        print()
        cprint("Building hair color signature...", C.WHITE)
        hair_signature = build_hair_signature(photo_paths, verbose=True)
        if hair_signature is not None:
            cprint(f"Hair signature: hue center "
                   f"{hair_signature['hue_center']:.1f} "
                   f"(from {hair_signature['samples']} photo(s))", C.CYAN)
            hair_log = []
            cprint("Hair stats will be written to hair_stats.csv after "
                   "the batch.", C.DIM)
        else:
            cprint("Hair logging disabled for this run.", C.YELLOW)

    return {
        "target_embedding": target_emb,
        "face_app": footage_app,
        "threshold": FACE_MATCH_THRESHOLD,
        "matches_dir": matches_dir,
        "hair_signature": hair_signature,
        "hair_log": hair_log,
    }


def _confirm_run(mode, folder):
    """
    Show a confirmation screen. Returns True if the user confirms.

    Args:
        mode   : mode dict from MODES
        folder : footage folder path (str)

    Returns:
        bool
    """
    videos = find_videos(Path(folder))

    print()
    section_header("CONFIRM RUN")
    cprint(f"  Mode        : {mode['name']}", C.WHITE)
    cprint(f"  Folder      : {folder}", C.WHITE)
    cprint(f"  Videos found: {len(videos)}", C.WHITE)

    cfg = mode["frame_config"]
    cprint(f"  Frame config: {cfg['width']}px, every {cfg['interval_seconds']}s, "
           f"{cfg['min_frames']}-{cfg['max_frames']} frames", C.CYAN)

    if mode["needs_target"]:
        cprint("  Deletion    : DISABLED (mode 4 is flag-only)",
               C.BRIGHT_GREEN, bold=True)
    else:
        delete_color = C.BRIGHT_RED if _delete_mode else C.BRIGHT_GREEN
        delete_str = "ON  (WILL DELETE)" if _delete_mode else "OFF (dry run)"
        cprint(f"  Delete mode : {delete_str}", delete_color, bold=True)

    print()

    if not videos:
        cprint("  No videos found. Press Enter to return to menu.", C.YELLOW)
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            pass
        return False

    try:
        ans = input("  Proceed? [Y/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return ans in ("", "y", "yes")


def _write_hair_csv(hair_log, matches_dir):
    """
    Write the hair stats CSV and print the top-N candidates.

    The CSV has one row per person crop analyzed in Mode 4. Rows are
    sorted by hair_frac descending so the most hair-similar crops are at
    the top.

    Columns:
        video      — source video filename
        frame      — frame index within the video
        person     — person index within that frame (1-based)
        face_px    — short-edge size of the detected face (0 if none)
        face_score — ArcFace cosine similarity to the target
                     (empty if no face was detected)
        hair_hue   — dominant hue of this person's head region
                     (empty if no colored hair pixels)
        hair_frac  — fraction of head pixels matching the target's hue
        matched    — True if this crop triggered a face match for this video

    Args:
        hair_log    : list of dicts from the pipeline
        matches_dir : the run's match crops directory; CSV is written here
    """
    if not hair_log:
        return

    matches_dir = Path(matches_dir)
    csv_path = matches_dir / "hair_stats.csv"

    sorted_log = sorted(
        hair_log,
        key=lambda r: (-r["hair_frac"], r["video"], r["frame"]),
    )

    columns = ["video", "frame", "person", "face_px", "face_score",
               "hair_hue", "hair_frac", "matched"]

    try:
        # Use the csv module rather than hand-joining strings, so that any
        # filename containing a comma is properly quoted/escaped.
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            for row in sorted_log:
                writer.writerow([row[c] for c in columns])
        cprint(f"\n[+] Hair stats written to: {csv_path}", C.BRIGHT_CYAN)
    except Exception as e:
        cprint(f"  WARN: could not write hair_stats.csv: {e}", C.YELLOW)
        return

    if HAIR_LOG_TOP_N > 0:
        candidates = [r for r in sorted_log if not r["matched"]]
        top = candidates[:HAIR_LOG_TOP_N]
        if top:
            print()
            cprint(f"Top {len(top)} hair-similar candidates "
                   f"(NOT face-matched):", C.BRIGHT_WHITE, bold=True)
            cprint(f"  {'video':<14} {'frame':>5}  {'face_px':>7}  "
                   f"{'hair_hue':>8}  {'hair_frac':>9}", C.DIM)
            for r in top:
                hue_str = (f"{r['hair_hue']:.1f}"
                           if r["hair_hue"] != "" else "—")
                face_str = (f"{r['face_score']:.3f}"
                            if r["face_score"] != "" else "—")
                cprint(f"  {r['video']:<14} {r['frame']:>5}  "
                       f"{r['face_px']:>3}px/{face_str:<5}  "
                       f"{hue_str:>8}  {r['hair_frac']:>9.3f}",
                       C.CYAN)
            cprint("  Sort the CSV by hair_frac in Excel for the full list.",
                   C.DIM)


# =============================================================================
# Batch runner
# =============================================================================

def _run_batch(folder, yolo_model, mode, context=None):
    """
    Shared batch loop used by every mode.

    `context` carries the extra kwargs the pipeline function needs:
      - Modes 1, 5: {"matches_dir": <path>} (for saving person crops)
      - Modes 4:    {"target_embedding", "face_app", "threshold",
                     "matches_dir", "hair_signature", "hair_log"}
      - Modes 2, 3: None / empty dict

    Args:
        folder     : footage folder path
        yolo_model : loaded YOLO model
        mode       : mode dict from MODES
        context    : dict of kwargs for the pipeline function
    """
    context = context or {}

    videos = find_videos(Path(folder))
    if not videos:
        cprint(f"No video files found in {folder}", C.YELLOW)
        return

    stats.reset()
    buckets = {}

    cfg = mode["frame_config"]
    
    # Determine the mode key (e.g., "1", "5") for the JSON summary
    mode_key = next((k for k, v in MODES.items() if v is mode), mode.get("name", "?"))

    print()
    cprint(f"Found {len(videos)} video(s) in {folder}",
           C.BRIGHT_WHITE, bold=True)
    cprint(f"Mode          : {mode['name']}", C.MAGENTA)
    cprint(f"YOLO model    : {MODEL_PATH.name} (conf >= {YOLO_CONF_THRESHOLD})",
           C.BLUE)
    cprint(f"Frame config  : {cfg['width']}px, every {cfg['interval_seconds']}s, "
           f"{cfg['min_frames']}-{cfg['max_frames']} frames", C.CYAN)

    if mode["needs_target"]:
        cprint(f"Target thresh : {context.get('threshold', '?')}", C.CYAN)
        cprint("Delete mode   : DISABLED (flag-only mode)",
               C.BRIGHT_GREEN, bold=True)
    else:
        delete_color = C.BRIGHT_RED if _delete_mode else C.BRIGHT_GREEN
        delete_str = "ON (will delete)" if _delete_mode else "OFF (dry run)"
        cprint(f"Delete mode   : {delete_str}", delete_color, bold=True)

    cprint("=" * 70, C.BRIGHT_CYAN)

    pipeline_start = time.perf_counter()
    pipeline_start_iso = datetime.now().isoformat()

    for idx, video in enumerate(videos, 1):
        print()
        cprint(f"[{idx}/{len(videos)}] {video.name}", C.ORANGE, bold=True)

        result = mode["pipeline_fn"](str(video), yolo_model, **context)
        stats.videos_processed += 1

        bucket, is_delete = mode["classify_fn"](result)
        mode["print_result"](result, bucket, is_delete)

        if is_delete and _delete_mode:
            try:
                os.remove(video)
                cprint(f"  ACTION: Deleted '{video.name}'", C.BRIGHT_RED)
                buckets.setdefault(bucket, []).append(video.name)
            except Exception as e:
                cprint(f"  ERROR deleting: {e}", C.RED)
                buckets.setdefault("failed", []).append(video.name)
        elif is_delete:
            cprint("  ACTION: Would delete (dry run)", C.YELLOW)
            buckets.setdefault(bucket, []).append(video.name)
        else:
            buckets.setdefault(bucket, []).append(video.name)

    pipeline_elapsed = time.perf_counter() - pipeline_start

    _print_summary(buckets, len(videos), pipeline_elapsed)
    stats.report()

    summary = {
        "started_at": pipeline_start_iso,
        "ended_at": datetime.now().isoformat(),
        "mode": mode_key, # Save just the key (e.g., "5") instead of the name
        "folder": folder,
        "delete_mode": (_delete_mode if not mode["needs_target"] else False),
        "qwen_model": LM_STUDIO_MODEL,
        "yolo_model": MODEL_PATH.name if MODEL_PATH else None,
        "frame_config": cfg,
        "total_videos": len(videos),
        "buckets": buckets,
        "wall_clock_seconds": round(pipeline_elapsed, 2),
        "yolo": {
            "frames": stats.yolo_frames,
            "seconds": round(stats.yolo_time, 2),
        },
    }

    if stats.qwen_frames > 0:
        summary["qwen"] = {
            "frames": stats.qwen_frames,
            "seconds": round(stats.qwen_time, 2),
            "prompt_tokens": stats.qwen_prompt_tokens,
            "completion_tokens": stats.qwen_completion_tokens,
            "total_tokens": stats.qwen_total_tokens,
        }

    if mode["needs_target"]:
        summary["face_and_hair"] = {
            "faces_detected": stats.faces_detected,
            "face_matches_found": stats.matches_found,
            "hair_matches_found": stats.hair_matches_found,
            "matches_dir": str(context.get("matches_dir", "")),
        }
        # Also expose crops.matches_dir so the app.py-side reader has a
        # single canonical key to look for, matching modes 1 and 5.
        summary["crops"] = {
            "matches_dir": str(context.get("matches_dir", "")),
        }
    elif mode.get("needs_crop_dir"):
        summary["crops"] = {
            "matches_dir": str(context.get("matches_dir", "")),
        }

    # Write hair stats CSV (Mode 4 only, if hair logging is active).
    if mode["needs_target"]:
        _write_hair_csv(context.get("hair_log"), context.get("matches_dir"))

    write_json_summary(summary)


def _print_summary(buckets, total, elapsed):
    """Print the grouped results summary."""
    print()
    section_header("RESULTS SUMMARY")
    cprint(f"Total videos processed  : {total}", C.WHITE)

    for name, items in sorted(buckets.items()):
        if not items:
            continue
        if name == "kept":
            color, label = C.BRIGHT_GREEN, "Kept"
        elif name == "matched":
            color, label = C.BRIGHT_GREEN, "Face matched (high confidence)"
        elif name == "matched_hair":
            color, label = C.BRIGHT_CYAN, "Hair matched (verify)"
        elif name == "no_match":
            color, label = C.CYAN, "No target match"
        elif name == "empty":
            color, label = C.YELLOW, "No person detected"
        elif name == "failed":
            color, label = C.YELLOW, "Failed / ambiguous (kept)"
        elif name == "deleted" or name.startswith("deleted_"):
            color = C.BRIGHT_RED if _delete_mode else C.YELLOW
            suffix = "" if _delete_mode else " (would delete)"
            label = name.replace("_", " ").title() + suffix
        else:
            color, label = C.WHITE, name
        cprint(f"  {label:<34}: {len(items)}", color)

    for name, items in sorted(buckets.items()):
        if not items:
            continue
        header = name.replace("_", " ").upper()
        if name == "matched":
            cprint(f"\nFACE MATCHED (high confidence):", C.BRIGHT_GREEN,
                   bold=True)
        elif name == "matched_hair":
            cprint(f"\nHAIR MATCHED (verify by eye):", C.BRIGHT_CYAN,
                   bold=True)
        else:
            cprint(f"\n{header}:", C.WHITE, bold=True)
        for fn in items:
            cprint(f"  - {fn}", C.DIM)

    print()
    cprint(f"Total wall-clock time   : {elapsed:.2f}s", C.BRIGHT_WHITE, bold=True)


# =============================================================================
# Main
# =============================================================================

def main():
    global _delete_mode, _lm_studio_ok

    log_path = init_logging()
    if log_path:
        cprint(f"Logging to: {log_path}", C.DIM)

    print_banner()

    if MODEL_PATH is None:
        cprint("ERROR: Could not find the YOLO model file.", C.BRIGHT_RED, bold=True)
        cprint(f"  Looked for: {_PROJECT_ROOT}/yolov8n.pt", C.YELLOW)
        cprint(f"  Also tried: {_PROJECT_ROOT}/models/yolov8n.pt", C.YELLOW)
        close_logging()
        sys.exit(1)

    # Nothing heavy is loaded at startup. YOLO loads on the first mode
    # selection; LM Studio is checked only for modes that need Qwen;
    # InsightFace loads only in Mode 4. The menu appears instantly.

    try:
        while True:
            choice = _show_menu()

            if choice == "q":
                break

            if choice == "d":
                _delete_mode = not _delete_mode
                continue

            if choice not in MODES:
                cprint(f"  Unknown choice '{choice}'.", C.YELLOW)
                continue

            mode = MODES[choice]

            # Step 1 — LM Studio check (only if the mode needs it).
            # Fail-fast here means we don't load YOLO for a mode that
            # cannot run anyway. Modes 4 and 5 skip this entirely.
            if mode["needs_qwen"] and not _ensure_lm_studio():
                cprint("", C.RESET)
                cprint("  ERROR: This mode requires LM Studio, which is "
                       "not reachable.", C.BRIGHT_RED, bold=True)
                cprint("  Start the server in LM Studio's Local Server tab "
                       "and try again.", C.YELLOW)
                cprint("", C.RESET)
                continue

            # Step 2 — Load YOLO (lazy, cached). Every mode needs it.
            yolo_model = _get_yolo_model()
            if yolo_model is None:
                cprint("  ERROR: YOLO model is not available.", C.BRIGHT_RED)
                continue

            # Step 3 — Build mode-specific context.
            # Mode 4 needs target photos; modes 1 and 5 need only a crop
            # directory. Modes 2 and 3 need no context at all.
            context = None
            if mode["needs_target"]:
                photos = _prompt_target_photos()
                if photos is None:
                    continue
                context = _build_target_context(photos)
                if context is None:
                    continue
            elif mode.get("needs_crop_dir"):
                context = _build_crop_context(mode)

            # Step 4 — Folder prompt.
            folder = _prompt_folder()
            if folder is None:
                continue

            if not _confirm_run(mode, folder):
                continue

            _run_batch(folder, yolo_model, mode, context)
    except KeyboardInterrupt:
        print()

    close_logging()
    cprint("Goodbye.", C.DIM)


if __name__ == "__main__":
    main()