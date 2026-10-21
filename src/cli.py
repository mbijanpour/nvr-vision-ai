"""
================================================================================
Entry point: interactive menu-driven CLI for the CCTV pipeline.

Run:
    python -m src.cli                 -> menu, prompt for folder
    python -m src.cli <folder>        -> menu, folder pre-filled

Modes:
  1. Person detection    — keep videos containing any human
  2. Female detection    — keep videos containing a female
  3. Male detection      — keep videos containing a male
  4. Target face match   — flag videos containing a specific person
                           (flag-only; never deletes)

Modes 1–3 require LM Studio. Mode 4 does not — it uses only YOLO and
InsightFace. If LM Studio is unavailable at startup, the menu still
opens but modes 1–3 are marked as unavailable.
================================================================================
"""

# ---- Ensure project root is on sys.path -----------------------------------
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
# ---------------------------------------------------------------------------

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
)
from src.analytics import stats
from src.banner import C, cprint, section_header, print_banner
from src.logging_setup import init_logging, write_json_summary, close_logging
from src.pipeline import (
    check_video_person,
    check_video_gender,
    check_video_male,
    check_video_face_target,
    find_videos,
)
from src.vlm import check_lm_studio


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# =============================================================================
# Module-level state
# =============================================================================

# Delete mode is SESSION-ONLY. It never persists to disk. Every fresh
# start begins in dry-run, no matter what happened in the previous session.
_delete_mode = DELETE_FILES

# Whether LM Studio was reachable at startup. Modes 1–3 need it; mode 4 does not.
_lm_studio_ok = False

# Lazy-loaded InsightFace model. Only initialized when mode 4 is first used.
_face_app_cache = None


def _get_face_app():
    """
    Return the shared InsightFace FaceAnalysis instance, loading it on
    first use and caching it for the rest of the session.

    The buffalo_l model (~280 MB) downloads on the very first call and is
    cached in ~/.insightface/models/ from then on.
    """
    global _face_app_cache
    if _face_app_cache is None:
        from src.face import load_face_model
        cprint("Loading InsightFace model (first call may take a few seconds)...",
               C.CYAN)
        _face_app_cache = load_face_model()
    return _face_app_cache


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
    Target mode is FLAG-ONLY.

    Every branch returns is_delete=False. Even if the session delete
    toggle is ON, mode 4 will never delete a file.
    """
    if result == "target_found":
        return ("matched", False)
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
        cprint("  RESULT: TARGET MATCH FOUND -> FLAGGED (not deleted)",
               C.BRIGHT_GREEN, bold=True)
    elif result == "no_target":
        cprint("  RESULT: No target match in this video.", C.CYAN)
    elif result == "empty":
        cprint("  RESULT: No person detected.", C.YELLOW)
    else:
        cprint("  RESULT: Analysis failed.", C.YELLOW)


# =============================================================================
# Mode registry
# =============================================================================
# To add a new mode later, add one entry here. The two flags control
# menu behaviour and the LM Studio check:
#   needs_qwen   : mode requires LM Studio (modes 1–3)
#   needs_target : mode requires target reference photos (mode 4)

MODES = {
    "1": {
        "name": "Person detection",
        "description": "Keep clips containing any human. Delete empty clips.",
        "pipeline_fn": check_video_person,
        "classify_fn": _classify_person,
        "print_result": _print_person_result,
        "frame_config": FRAME_CONFIG_PERSON,
        "needs_qwen": True,
        "needs_target": False,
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
        "name": "Target face match",
        "description": "Flag clips containing a specific person (face match). "
                       "Flag only — never deletes.",
        "pipeline_fn": check_video_face_target,
        "classify_fn": _classify_target,
        "print_result": _print_target_result,
        "frame_config": FRAME_CONFIG_FACE,
        "needs_qwen": False,
        "needs_target": True,
    },
}


# =============================================================================
# Folder memory (small text file under logs/)
# =============================================================================

def _load_last_folder():
    try:
        return (LOGS_DIR / ".last_folder").read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _save_last_folder(path):
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        (LOGS_DIR / ".last_folder").write_text(path, encoding="utf-8")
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
    delete_str = "ON  (WILL DELETE)" if _delete_mode else "OFF (dry run)"
    cprint(f"  Delete mode : {delete_str}", delete_color, bold=True)

    qwen_status = "available" if _lm_studio_ok else "NOT AVAILABLE"
    qwen_color = C.MAGENTA if _lm_studio_ok else C.YELLOW
    cprint(f"  Qwen model  : {LM_STUDIO_MODEL} ({qwen_status})", qwen_color)

    cprint(f"  YOLO model  : {MODEL_PATH.name if MODEL_PATH else 'NOT FOUND'}",
           C.BLUE)
    print()

    cprint("  Modes:", C.BRIGHT_WHITE, bold=True)
    for key, mode in MODES.items():
        cfg = mode["frame_config"]
        unavailable = mode["needs_qwen"] and not _lm_studio_ok
        name_color = C.YELLOW if unavailable else C.WHITE
        warn = "  (requires LM Studio)" if unavailable else ""
        cprint(f"  [{key}] {mode['name']}{warn}", name_color)
        cprint(f"        {mode['description']}", C.DIM)
        cprint(f"        {cfg['width']}px, every {cfg['interval_seconds']}s, "
               f"{cfg['min_frames']}-{cfg['max_frames']} frames", C.DIM)

    print()
    cprint("  [d] Toggle delete mode (modes 1-3 only)", C.WHITE)
    cprint("  [q] Quit", C.WHITE)
    print()

    try:
        return input("  Select: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "q"


def _prompt_folder(initial_default=""):
    """
    Ask for a folder, offering the last-used one as a default.

    Returns the chosen path (str), or None if the user wants to go back.
    """
    default = initial_default or _load_last_folder()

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

    Accepts:
      - A folder path (all images inside are used)
      - A single image file path
      - Multiple image paths separated by ';'

    Returns list of Path objects, or None if the user cancels.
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


def _build_target_context(photo_paths):
    """
    Load target photos, build the averaged target embedding, and return
    the context dict passed as **kwargs to check_video_face_target().

    Returns the context dict on success, or None if the embedding could
    not be built (e.g. no usable face in any reference photo).
    """
    from src.face import load_target_embedding

    face_app = _get_face_app()

    print()
    section_header("BUILDING TARGET EMBEDDING")
    cprint(f"Loading {len(photo_paths)} reference photo(s)...", C.WHITE)

    try:
        target_emb, diag = load_target_embedding(
            photo_paths, face_app, verbose=True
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

    return {
        "target_embedding": target_emb,
        "face_app": face_app,
        "threshold": FACE_MATCH_THRESHOLD,
        "matches_dir": matches_dir,
    }


def _confirm_run(mode, folder):
    """Show a confirmation screen. Returns True if the user confirms."""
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


# =============================================================================
# Batch runner
# =============================================================================

def _run_batch(folder, yolo_model, mode, context=None):
    """
    Shared batch loop used by every mode.

    `context` carries the extra kwargs mode 4 needs (target_embedding,
    face_app, threshold, matches_dir). Modes 1-3 pass None.
    """
    context = context or {}

    videos = find_videos(Path(folder))
    if not videos:
        cprint(f"No video files found in {folder}", C.YELLOW)
        return

    stats.reset()
    buckets = {}

    cfg = mode["frame_config"]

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
        "mode": mode["name"],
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
        summary["face"] = {
            "faces_detected": stats.faces_detected,
            "matches_found": stats.matches_found,
            "matches_dir": str(context.get("matches_dir", "")),
        }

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
            color, label = C.BRIGHT_GREEN, "Target matched (flagged)"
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
        cprint(f"\n{header}:", C.WHITE, bold=True)
        for fn in items:
            cprint(f"  - {fn}", C.DIM)

    print()
    cprint(f"Total wall-clock time   : {elapsed:.2f}s", C.BRIGHT_WHITE, bold=True)


# =============================================================================
# Main
# =============================================================================

def _try_check_lm_studio():
    """
    Attempt the LM Studio preflight. Return True if it passed, False
    otherwise. Unlike check_lm_studio(), this never calls sys.exit() —
    the caller decides whether the failure is fatal.

    For mode 4, LM Studio is not needed, so a failure here is not fatal.
    """
    try:
        check_lm_studio()
        return True
    except SystemExit:
        return False


def main(initial_folder=None):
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

    cprint("Checking LM Studio (required for modes 1-3, optional for mode 4)...",
           C.CYAN)
    _lm_studio_ok = _try_check_lm_studio()
    if not _lm_studio_ok:
        cprint("WARN: LM Studio unavailable. Modes 1-3 will be disabled; "
               "mode 4 will still work.", C.YELLOW)

    cprint(f"[+] Loading YOLO model from: {MODEL_PATH}", C.GREEN)
    from ultralytics import YOLO
    yolo_model = YOLO(str(MODEL_PATH))

    pending_folder = initial_folder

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

            if mode["needs_qwen"] and not _lm_studio_ok:
                cprint("  ERROR: This mode requires LM Studio. Start the "
                       "server and restart.", C.BRIGHT_RED)
                continue

            # Mode 4 needs target context before we know the folder.
            context = None
            if mode["needs_target"]:
                photos = _prompt_target_photos()
                if photos is None:
                    continue
                context = _build_target_context(photos)
                if context is None:
                    continue

            folder = _prompt_folder(pending_folder)
            pending_folder = ""   # only pre-fill on first iteration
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
    main(sys.argv[1] if len(sys.argv) > 1 else None)