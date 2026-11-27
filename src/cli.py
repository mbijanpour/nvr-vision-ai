"""
================================================================================
Entry point: interactive menu-driven CLI for the CCTV pipeline.

Run:
    python -m src.cli

Modes (see MODES in this file; this is the authoritative numbering):
  1. Human detection    — keep videos containing any human
                          (YOLO + Qwen confirmation; saves a crop of
                           each confirmed human to
                           logs/person_matches/run_YYYYMMDD_HHMMSS/)
                          Deletes empty clips when delete mode is ON.
  2. Human detection    — keep videos containing any human, no LM Studio
     (YOLO only)          required. Faster than mode 1 but subject to YOLO
                          false positives. Saves a crop of each detected
                          human to logs/yolo_person_matches/run_*/.
                          Deletes empty clips when delete mode is ON.
  3. Male detection     — keep videos containing a male.
                          Deletes female-only and empty clips when delete
                          mode is ON.
  4. Female detection   — keep videos containing a female.
                          Deletes male-only and empty clips when delete
                          mode is ON.
  5. Known faces match  — flag videos containing anyone from the
                          known-faces database, by FACE (high
                          confidence) or by HAIR (medium confidence).
                          Flag only — never deletes.
  F. Face capture       — save every detected face as a crop for later
                          filing into targets/. Capture only — never
                          deletes.

Startup only verifies the YOLO model file exists and prints the menu.
Expensive resources are loaded lazily, on first use:

  - LM Studio / Qwen   : checked when a mode with needs_qwen=True is selected.
                          Re-checked on the next attempt after a failure.
  - YOLO model         : loaded when any mode is selected. Cached after
                          first load.
  - Face models        : YOLOv8-Face (detection) and InsightFace ArcFace
                          (embeddings) are loaded once, in Mode 5 and Mode F.

Modes 1 and 2 save human crops to logs/person_matches/run_*/ and
logs/yolo_person_matches/run_*/ respectively — the different
subdirectories let you compare Qwen-confirmed vs YOLO-only detections
side by side. Mode 5 saves face/hair crops to logs/matches/run_*/ and
is the only mode that writes hair_stats.csv or has two confidence tiers.

The folder path is always prompted after the mode is selected. No path is
accepted at the command line. Mode 5 reads its identities from the
known-faces database (logs/faces_db.pkl), so no reference photos are
requested.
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
    YOLO_CONF_THRESHOLD,
    DELETE_FILES,
    MODEL_PATH,
    YOLO_MODEL_NAME,
    LOGS_DIR,
    FRAME_CONFIG_PERSON,
    FRAME_CONFIG_GENDER,
    FRAME_CONFIG_FACE,
    FACE_DB_PATH,
    KNOWN_FACE_THRESHOLD,
    HAIR_LOG_ENABLED,
    HAIR_LOG_TOP_N,
    FACE_YOLO_MODEL_NAME,
)
import config.settings as settings
from src.analytics import stats
from src.banner import C, cprint, section_header, print_banner
from src.logging_setup import init_logging, write_json_summary, close_logging
from src.pipeline import (
    check_video_person,
    check_video_person_yolo,
    check_video_gender,
    check_video_male,
    check_video_face_target,
    check_video_face_capture,
    find_videos,
    reset_video_counters,
)
from src.run_config import RunConfig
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
_yolo_model_cache = None          # YOLO person detector — used by every mode
_face_detector_cache = None       # YOLOv8-Face detector (mode 5)
_arcface_cache = None             # InsightFace ArcFace embedder (mode 5)


# =============================================================================
# Lazy model loaders
# =============================================================================

def _get_yolo_model():
    """
    Return the shared YOLO model, loading it on first use and caching it
    for the rest of the session.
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


def _get_face_detector():
    """Return the shared YOLOv8-Face detector."""
    global _face_detector_cache
    if _face_detector_cache is None:
        from src.face import load_face_detector
        cprint(f"[+] Loading YOLOv8-Face detector ({FACE_YOLO_MODEL_NAME})...", C.CYAN)
        try:
            _face_detector_cache = load_face_detector()
        except RuntimeError as e:
            cprint(f"ERROR: {e}", C.BRIGHT_RED)
            return None
    return _face_detector_cache


def _get_arcface_model():
    """Return the shared InsightFace ArcFace embedding model."""
    global _arcface_cache
    if _arcface_cache is None:
        from src.face import load_arcface_model
        cprint("[+] Loading InsightFace ArcFace model...", C.CYAN)
        try:
            _arcface_cache = load_arcface_model()
        except Exception as e:
            cprint(f"ERROR: could not load ArcFace: {e}", C.BRIGHT_RED)
            return None
    return _arcface_cache


# =============================================================================
# LM Studio lazy check
# =============================================================================

def _try_check_lm_studio():
    """Attempt the LM Studio preflight. Never calls sys.exit()."""
    try:
        check_lm_studio()
        return True
    except SystemExit:
        return False


def _ensure_lm_studio():
    """Ensure LM Studio is available for the current session."""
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
    """Target mode is FLAG-ONLY with two confidence tiers."""
    if result == "target_found":
        return ("matched", False)
    if result == "target_found_hair":
        return ("matched_hair", False)
    if result == "no_target":
        return ("no_match", False)
    if result == "empty":
        return ("empty", False)
    return ("failed", False)


def _print_person_result(result, bucket, is_delete, log=cprint):
    if result is True:
        log("RESULT: HUMAN CONFIRMED -> KEEP", C.BRIGHT_GREEN, bold=True)
    elif result is False:
        log("RESULT: NO HUMAN -> DELETE CANDIDATE", C.BRIGHT_RED, bold=True)
    else:
        log("RESULT: Analysis failed -> KEEPING for safety", C.YELLOW, bold=True)


def _print_person_yolo_result(result, bucket, is_delete, log=cprint):
    """Print helper for mode 2 (YOLO-only person detection)."""
    if result is True:
        log("RESULT: HUMAN DETECTED (YOLO) -> KEEP", C.BRIGHT_GREEN, bold=True)
    elif result is False:
        log("RESULT: NO HUMAN -> DELETE CANDIDATE", C.BRIGHT_RED, bold=True)
    else:
        log("RESULT: Analysis failed -> KEEPING for safety", C.YELLOW, bold=True)


def _print_female_result(result, bucket, is_delete, log=cprint):
    if result == "female":
        log("RESULT: FEMALE CONFIRMED -> KEEP", C.BRIGHT_GREEN, bold=True)
    elif result == "male":
        log("RESULT: MALE ONLY -> DELETE CANDIDATE", C.BRIGHT_RED, bold=True)
    elif result == "empty":
        log("RESULT: NO PERSON -> DELETE CANDIDATE", C.BRIGHT_RED, bold=True)
    else:
        log("RESULT: Analysis failed / ambiguous -> KEEPING for safety", C.YELLOW, bold=True)


def _print_male_result(result, bucket, is_delete, log=cprint):
    if result == "male":
        log("RESULT: MALE CONFIRMED -> KEEP", C.BRIGHT_GREEN, bold=True)
    elif result == "female":
        log("RESULT: FEMALE ONLY -> DELETE CANDIDATE", C.BRIGHT_RED, bold=True)
    elif result == "empty":
        log("RESULT: NO PERSON -> DELETE CANDIDATE", C.BRIGHT_RED, bold=True)
    else:
        log("RESULT: Analysis failed / ambiguous -> KEEPING for safety", C.YELLOW, bold=True)


def _print_target_result(result, bucket, is_delete, log=cprint):
    if result == "target_found":
        log("RESULT: FACE MATCH -> FLAGGED (high confidence)", C.BRIGHT_GREEN, bold=True)
    elif result == "target_found_hair":
        log("RESULT: HAIR MATCH -> FLAGGED (verify by eye)", C.BRIGHT_CYAN, bold=True)
    elif result == "no_target":
        log("RESULT: No target match in this video.", C.CYAN)
    elif result == "empty":
        log("RESULT: No person detected.", C.YELLOW)
    else:
        log("RESULT: Analysis failed.", C.YELLOW)


# =============================================================================
# Mode registry
# =============================================================================

MODES = {
    "1": {
        "name": "Human detection (YOLO + VLM)",
        "description": "Keep clips containing any human, confirmed by Qwen. Delete empty clips. Saves a crop of each confirmed human.",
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
        "name": "Human detection (YOLO Only)",
        "description": "Keep clips containing any human. No LM Studio required. Faster than mode 1 but subject to YOLO false positives. Saves a crop of each detected human.",
        "pipeline_fn": check_video_person_yolo,
        "classify_fn": _classify_person,
        "print_result": _print_person_yolo_result,
        "frame_config": FRAME_CONFIG_PERSON,
        "needs_qwen": False,
        "needs_target": False,
        "needs_crop_dir": True,
        "crop_dir_slug": "yolo_person_matches",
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
        "name": "Female detection",
        "description": "Keep clips containing a female. Delete male-only and empty.",
        "pipeline_fn": check_video_gender,
        "classify_fn": _classify_female,
        "print_result": _print_female_result,
        "frame_config": FRAME_CONFIG_GENDER,
        "needs_qwen": True,
        "needs_target": False,
    },
    "5": {
        "name": "Face recognition (YOLO + ARC)",
        "description": "Flag clips containing anyone in the known-faces database. ArcFace face match is high confidence; hair colour is the fallback. Flag only, never deletes.",
        "pipeline_fn": check_video_face_target,
        "classify_fn": _classify_target,
        "print_result": _print_target_result,
        "frame_config": FRAME_CONFIG_FACE,
        "needs_qwen": False,
        "needs_target": True,
    },
    "F": {
        "name": "Face Capture (YOLOv8-Face)",
        "description": "Harvest every face found by YOLOv8-Face and save the crops so they can be filed into targets/<person_name>/. No Qwen, no database matching.",
        "pipeline_fn": check_video_face_capture,
        "classify_fn": lambda r: ("faces_found", False) if r == "faces_found" else ("empty", False),
        "print_result": lambda r, b, d, log=cprint: log(f"  RESULT: {r}", C.CYAN),
        "frame_config": FRAME_CONFIG_FACE,
        "needs_qwen": False,
        "needs_target": False,
        "needs_crop_dir": True,
        "crop_dir_slug": "face_captures",
    },
}


def _mode_never_deletes(mode):
    """
    True for modes that flag or capture only and never remove a video.

    Mode 5 (known faces) and mode F (face capture) both return a classify
    tuple whose is_delete flag is always False, so delete mode stays inert
    there; the confirmation screens and run summary say so explicitly.
    """
    return bool(mode["needs_target"]) or mode["pipeline_fn"] is check_video_face_capture


# =============================================================================
# Folder memory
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
        delete_str = "ON  (WILL DELETE — modes 1, 2, 3, 4 only)"
    else:
        delete_str = "OFF (dry run)"
    cprint(f"Delete mode : {delete_str}", delete_color, bold=True)

    if _lm_studio_ok is True:
        cprint(f"Qwen model  : {settings.LM_STUDIO_MODEL} (available)", C.MAGENTA)
    elif _lm_studio_ok is False:
        cprint(f"Qwen model  : {settings.LM_STUDIO_MODEL} (unavailable)", C.YELLOW)
    else:
        cprint(f"Qwen model  : {settings.LM_STUDIO_MODEL}", C.DIM)

    yolo_status = "loaded" if _yolo_model_cache is not None else "not loaded"
    cprint(f"YOLO model  : {MODEL_PATH.name if MODEL_PATH else 'NOT FOUND'} ({yolo_status})", C.BLUE)
    print()

    cprint("Modes:", C.BRIGHT_WHITE, bold=True)
    for key, mode in MODES.items():
        cfg = mode["frame_config"]
        cprint(f"[{key}] {mode['name']}", C.WHITE)
        cprint(f"      {mode['description']}", C.DIM)
        cprint(f"      {cfg['width']}px, every {cfg['interval_seconds']}s, {cfg['min_frames']}-{cfg['max_frames']} frames", C.DIM)

    print()
    cprint("[d] Toggle delete mode (does not affect modes 5 and F — flag/capture only)", C.WHITE)
    cprint("[q] Quit", C.WHITE)
    print()

    try:
        return input("Select: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "q"


def _prompt_folder():
    """Ask for a folder, offering the last-used one as a default."""
    default = _load_last_folder()

    while True:
        prompt_text = "Folder path"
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
            cprint("Enter a folder path, or 'q' to go back.", C.YELLOW)
            continue

        p = Path(path)
        if not p.is_dir():
            cprint(f"ERROR: '{path}' is not a folder.", C.RED)
            default = path
            continue

        _save_last_folder(str(p))
        return str(p)


# =============================================================================
# Context builders
# =============================================================================

def _build_crop_context(mode):
    """Build a context dict for crop-only modes (1, 2 and F) that need no target photos."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = mode.get("crop_dir_slug", "crops")
    matches_dir = LOGS_DIR / slug / f"run_{ts}"
    matches_dir.mkdir(parents=True, exist_ok=True)
    cprint(f"\nCrops will be saved to: {matches_dir}", C.CYAN)
    return {"matches_dir": matches_dir}


def _build_target_context(photo_paths=None):
    """Load the known-faces database and build the context dict."""
    from services.face_db import database_hair_signatures, load_face_database

    print()
    section_header("KNOWN FACES DATABASE")

    try:
        face_db = load_face_database(FACE_DB_PATH)
    except RuntimeError as e:
        cprint(f"ERROR: {e}", C.BRIGHT_RED)
        return None

    people = face_db.get("people") or {}
    if not people:
        cprint("ERROR: the known-faces database is empty or missing.", C.BRIGHT_RED, bold=True)
        cprint(f"Expected file: {FACE_DB_PATH}", C.YELLOW)
        cprint("Add photos under targets/<person name>/ and then run 'Rebuild Face Database' (dashboard sidebar).", C.YELLOW)
        return None

    cprint(f"Database      : {FACE_DB_PATH}", C.WHITE)
    cprint(f"Known people  : {len(people)}", C.WHITE)
    for name in sorted(people):
        entry = people[name] or {}
        samples = entry.get("samples", 0)
        hair = "yes" if entry.get("hair_signature") else "no"
        cprint(f"- {name:<24} samples={samples:<4} hair_sig={hair}", C.DIM)

    skipped = face_db.get("skipped") or []
    if skipped:
        cprint(f"Skipped (no usable face in any photo): {', '.join(str(s) for s in skipped)}", C.YELLOW)

    print()
    face_detector = _get_face_detector()
    if face_detector is None:
        return None
    arcface_model = _get_arcface_model()
    if arcface_model is None:
        return None

    hair_signatures = database_hair_signatures(face_db)
    hair_log = [] if HAIR_LOG_ENABLED else None
    if hair_signatures:
        cprint(f"Hair fallback  : {len(hair_signatures)} signature(s)", C.CYAN)
        if hair_log is not None:
            cprint("Hair stats will be written to hair_stats.csv after the batch.", C.DIM)
    else:
        cprint("Hair fallback  : unavailable (no hair signatures in DB)", C.YELLOW)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    matches_dir = LOGS_DIR / "matches" / f"run_{ts}"
    matches_dir.mkdir(parents=True, exist_ok=True)
    cprint(f"\nMatch crops will be saved to: {matches_dir}", C.CYAN)

    return {
        "face_db": face_db,
        "face_detector": face_detector,
        "arcface_model": arcface_model,
        "threshold": KNOWN_FACE_THRESHOLD,
        "matches_dir": matches_dir,
        "hair_signatures": hair_signatures,
        "hair_log": hair_log,
    }


def _confirm_run(mode, folder):
    """Show a confirmation screen. Returns True if the user confirms."""
    videos = find_videos(Path(folder))

    print()
    section_header("CONFIRM RUN")
    cprint(f"Mode        : {mode['name']}", C.WHITE)
    cprint(f"Folder      : {folder}", C.WHITE)
    cprint(f"Videos found: {len(videos)}", C.WHITE)

    cfg = mode["frame_config"]
    cprint(f"Frame config: {cfg['width']}px, every {cfg['interval_seconds']}s, {cfg['min_frames']}-{cfg['max_frames']} frames", C.CYAN)

    if _mode_never_deletes(mode):
        cprint("Deletion    : DISABLED (flag/capture mode)", C.BRIGHT_GREEN, bold=True)
    else:
        delete_color = C.BRIGHT_RED if _delete_mode else C.BRIGHT_GREEN
        delete_str = "ON  (WILL DELETE)" if _delete_mode else "OFF (dry run)"
        cprint(f"Delete mode : {delete_str}", delete_color, bold=True)

    print()

    if not videos:
        cprint("No videos found. Press Enter to return to menu.", C.YELLOW)
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            pass
        return False

    try:
        ans = input("Proceed? [Y/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return ans in ("", "y", "yes")


def _write_hair_csv(hair_log, matches_dir):
    """Write the hair stats CSV and print the top-N candidates."""
    if not hair_log:
        return

    matches_dir = Path(matches_dir)
    csv_path = matches_dir / "hair_stats.csv"

    sorted_log = sorted(
        hair_log,
        key=lambda r: (-r["hair_frac"], r["video"], r["frame"]),
    )

    columns = ["video", "frame", "person", "face_px", "face_score",
               "identity", "hair_hue", "hair_frac", "matched", "match_type"]

    try:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            for row in sorted_log:
                writer.writerow([row[c] for c in columns])
        cprint(f"\n[+] Hair stats written to: {csv_path}", C.BRIGHT_CYAN)
    except Exception as e:
        cprint(f"WARN: could not write hair_stats.csv: {e}", C.YELLOW)
        return

    if HAIR_LOG_TOP_N > 0:
        candidates = [r for r in sorted_log if not r["matched"]]
        top = candidates[:HAIR_LOG_TOP_N]
        if top:
            print()
            cprint(f"Top {len(top)} hair-similar candidates (NOT face-matched):", C.BRIGHT_WHITE, bold=True)
            cprint(f"{'video':<14} {'frame':>5}  {'face_px':>7}  {'hair_hue':>8}  {'hair_frac':>9}", C.DIM)
            for r in top:
                hue_str = (f"{r['hair_hue']:.1f}" if r["hair_hue"] != "" else "—")
                face_str = (f"{r['face_score']:.3f}" if r["face_score"] != "" else "—")
                cprint(f"{r['video']:<14} {r['frame']:>5}  {r['face_px']:>3}px/{face_str:<5}  {hue_str:>8}  {r['hair_frac']:>9.3f}", C.CYAN)
            cprint("Sort the CSV by hair_frac in Excel for the full list.", C.DIM)


# =============================================================================
# Batch runner
# =============================================================================

def _run_batch(folder, yolo_model, mode, context=None, run_config=None):
    """Shared batch loop used by every mode. Always returns the bucket dict."""
    context = context or {}
    run_cfg = run_config or RunConfig()
    log = run_cfg.log

    videos = find_videos(Path(folder))
    if not videos:
        log(f"No video files found in {folder}", C.YELLOW)
        return {}

    stats.reset()
    reset_video_counters()
    buckets = {}
    cancelled = False

    frame_cfg = mode["frame_config"]
    mode_key = next((k for k, v in MODES.items() if v is mode), mode.get("name", "?"))

    effective_delete = (run_cfg.delete_mode
                        if run_cfg.delete_mode is not None else _delete_mode)
    if _mode_never_deletes(mode):
        effective_delete = False

    print()
    log(f"Mode          : {mode['name']}", C.MAGENTA)
    log(f"YOLO model    : {MODEL_PATH.name} (conf >= {YOLO_CONF_THRESHOLD})", C.BLUE)
    log(f"Face model    : {FACE_YOLO_MODEL_NAME}", C.BLUE)
    log(f"Frame config  : {frame_cfg['width']}px, every "
        f"{frame_cfg['interval_seconds']}s, "
        f"{frame_cfg['min_frames']}-{frame_cfg['max_frames']} frames", C.CYAN)

    if mode["needs_target"]:
        known_people = len(((context or {}).get("face_db") or {}).get("people") or {})
        log(f"Known faces   : {known_people} person(s) in DB", C.CYAN)
        log(f"Face threshold: {context.get('threshold', '?')}", C.CYAN)
        log("Delete mode   : DISABLED (flag-only mode)",
            C.BRIGHT_GREEN, bold=True)
    elif _mode_never_deletes(mode):
        log("Delete mode   : DISABLED (capture-only mode)",
            C.BRIGHT_GREEN, bold=True)
    else:
        delete_color = C.BRIGHT_RED if effective_delete else C.BRIGHT_GREEN
        delete_str = "ON (will delete)" if effective_delete else "OFF (dry run)"
        log(f"Delete mode   : {delete_str}", delete_color, bold=True)

    log("=" * 70, C.BRIGHT_CYAN)

    pipeline_start = time.perf_counter()
    pipeline_start_iso = datetime.now().isoformat()

    for idx, video in enumerate(videos, 1):
        if run_cfg.cancelled():
            cancelled = True
            log(f"[{idx}/{len(videos)}] Cancelled before starting "
                f"'{video.name}'.", C.YELLOW, bold=True)
            break

        print()
        log(f"[{idx}/{len(videos)}] {video.name}", C.ORANGE, bold=True)

        result = mode["pipeline_fn"](str(video), yolo_model,
                                     run_config=run_cfg, **context)

        if result == "cancelled":
            cancelled = True
            buckets.setdefault("cancelled", []).append(video.name)
            log(f"ACTION: Stopped during '{video.name}' - file left untouched.",
                C.YELLOW, bold=True)
            break

        stats.videos_processed += 1

        bucket, is_delete = mode["classify_fn"](result)
        mode["print_result"](result, bucket, is_delete, log=log)

        if is_delete and effective_delete:
            try:
                os.remove(video)
                log(f"ACTION: Deleted '{video.name}'", C.BRIGHT_RED)
                buckets.setdefault(bucket, []).append(video.name)
            except Exception as e:
                log(f"ERROR deleting: {e}", C.RED)
                buckets.setdefault("failed", []).append(video.name)
        elif is_delete:
            log("ACTION: Would delete (dry run)", C.YELLOW)
            buckets.setdefault(bucket, []).append(video.name)
        else:
            buckets.setdefault(bucket, []).append(video.name)

    pipeline_elapsed = time.perf_counter() - pipeline_start

    _print_summary(buckets, len(videos), pipeline_elapsed, log=log,
                   delete_mode=effective_delete, cancelled=cancelled)
    stats.report(log=log)

    summary = {
        "started_at": pipeline_start_iso,
        "ended_at": datetime.now().isoformat(),
        "mode": mode_key,
        "folder": str(folder),
        "delete_mode": effective_delete,
        "cancelled": cancelled,
        "qwen_model": settings.LM_STUDIO_MODEL,
        "yolo_model": MODEL_PATH.name if MODEL_PATH else None,
        "frame_config": frame_cfg,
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
        summary["crops"] = {
            "matches_dir": str(context.get("matches_dir", "")),
        }
    elif mode.get("needs_crop_dir"):
        summary["crops"] = {
            "matches_dir": str(context.get("matches_dir", "")),
        }

    if mode["needs_target"]:
        _write_hair_csv(context.get("hair_log"), context.get("matches_dir"))

    write_json_summary(summary)
    return buckets


def _print_summary(buckets, total, elapsed, log=cprint, delete_mode=None,
                   cancelled=False):
    """Print the grouped results summary."""
    if delete_mode is None:
        delete_mode = _delete_mode
    print()
    log("RESULTS SUMMARY", C.BRIGHT_CYAN, bold=True)
    log(f"Total videos processed  : {total}", C.WHITE)
    if cancelled:
        log("Run cancelled early - remaining videos were not analysed.",
            C.YELLOW, bold=True)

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
        elif name == "cancelled":
            color, label = C.YELLOW, "Cancelled mid-scan (untouched)"
        elif name == "deleted" or name.startswith("deleted_"):
            color = C.BRIGHT_RED if delete_mode else C.YELLOW
            suffix = "" if delete_mode else " (would delete)"
            label = name.replace("_", " ").title() + suffix
        else:
            color, label = C.WHITE, name
        log(f"{label:<34}: {len(items)}", color)

    for name, items in sorted(buckets.items()):
        if not items:
            continue
        header = name.replace("_", " ").upper()
        if name == "matched":
            log("\nFACE MATCHED (high confidence):", C.BRIGHT_GREEN, bold=True)
        elif name == "matched_hair":
            log("\nHAIR MATCHED (verify by eye):", C.BRIGHT_CYAN, bold=True)
        else:
            log(f"\n{header}:", C.WHITE, bold=True)
        for fn in items:
            log(f"- {fn}", C.DIM)

    print()
    log(f"Total wall-clock time   : {elapsed:.2f}s",
        C.BRIGHT_WHITE, bold=True)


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
        cprint(f"Looked for: {_PROJECT_ROOT}/{YOLO_MODEL_NAME}", C.YELLOW)
        cprint(f"Also tried: {_PROJECT_ROOT}/models/{YOLO_MODEL_NAME}", C.YELLOW)
        close_logging()
        sys.exit(1)

    try:
        while True:
            choice = _show_menu()

            if choice == "q":
                break

            if choice == "d":
                _delete_mode = not _delete_mode
                continue

            if choice not in MODES and choice.upper() in MODES:
                choice = choice.upper()

            if choice not in MODES:
                cprint(f"Unknown choice '{choice}'.", C.YELLOW)
                continue

            mode = MODES[choice]

            if mode["needs_qwen"] and not _ensure_lm_studio():
                cprint("", C.RESET)
                cprint("ERROR: This mode requires LM Studio, which is not reachable.", C.BRIGHT_RED, bold=True)
                cprint("Start the server in LM Studio's Local Server tab and try again.", C.YELLOW)
                cprint("", C.RESET)
                continue

            yolo_model = _get_yolo_model()
            if yolo_model is None:
                cprint("ERROR: YOLO model is not available.", C.BRIGHT_RED)
                continue

            context = None
            if mode["needs_target"]:
                context = _build_target_context()
                if context is None:
                    continue
            elif mode.get("needs_crop_dir"):
                context = _build_crop_context(mode)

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