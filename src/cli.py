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

Each mode uses its own frame config (see config/settings.py):
  - Person mode: 512px, 7s interval
  - Gender modes: 768px, 4s interval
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
)
from src.analytics import stats
from src.banner import C, cprint, section_header, print_banner
from src.logging_setup import init_logging, write_json_summary, close_logging
from src.pipeline import (
    check_video_person,
    check_video_gender,
    check_video_male,
    find_videos,
)
from src.vlm import check_lm_studio


# =============================================================================
# Module-level state
# =============================================================================

# Delete mode is SESSION-ONLY. It never persists to disk. Every fresh
# start begins in dry-run, no matter what happened in the previous session.
_delete_mode = DELETE_FILES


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


# =============================================================================
# Mode registry
# =============================================================================
# To add a new mode later (e.g. face recognition), add one entry here.
# The frame_config key is used only for the run-header display.

MODES = {
    "1": {
        "name": "Person detection",
        "description": "Keep clips containing any human. Delete empty clips.",
        "pipeline_fn": check_video_person,
        "classify_fn": _classify_person,
        "print_result": _print_person_result,
        "frame_config": FRAME_CONFIG_PERSON,
    },
    "2": {
        "name": "Female detection",
        "description": "Keep clips containing a female. Delete male-only and empty.",
        "pipeline_fn": check_video_gender,
        "classify_fn": _classify_female,
        "print_result": _print_female_result,
        "frame_config": FRAME_CONFIG_GENDER,
    },
    "3": {
        "name": "Male detection",
        "description": "Keep clips containing a male. Delete female-only and empty.",
        "pipeline_fn": check_video_male,
        "classify_fn": _classify_male,
        "print_result": _print_male_result,
        "frame_config": FRAME_CONFIG_GENDER,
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
    cprint(f"  Qwen model  : {LM_STUDIO_MODEL}", C.MAGENTA)
    cprint(f"  YOLO model  : {MODEL_PATH.name if MODEL_PATH else 'NOT FOUND'}",
           C.BLUE)
    print()

    cprint("  Modes:", C.BRIGHT_WHITE, bold=True)
    for key, mode in MODES.items():
        cfg = mode["frame_config"]
        cprint(f"  [{key}] {mode['name']}", C.WHITE)
        cprint(f"        {mode['description']}", C.DIM)
        cprint(f"        {cfg['width']}px, every {cfg['interval_seconds']}s, "
               f"{cfg['min_frames']}-{cfg['max_frames']} frames", C.DIM)

    print()
    cprint("  [d] Toggle delete mode", C.WHITE)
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

def _run_batch(folder, yolo_model, mode):
    """Shared batch loop used by every mode."""
    videos = find_videos(Path(folder))
    if not videos:
        cprint(f"No video files found in {folder}", C.YELLOW)
        return

    stats.reset()
    buckets = {}   # bucket_name -> [filenames]

    cfg = mode["frame_config"]

    print()
    cprint(f"Found {len(videos)} video(s) in {folder}",
           C.BRIGHT_WHITE, bold=True)
    cprint(f"Mode          : {mode['name']}", C.MAGENTA)
    cprint(f"YOLO model    : {MODEL_PATH.name} (conf >= {YOLO_CONF_THRESHOLD})",
           C.BLUE)
    cprint(f"Frame config  : {cfg['width']}px, every {cfg['interval_seconds']}s, "
           f"{cfg['min_frames']}-{cfg['max_frames']} frames", C.CYAN)
    delete_color = C.BRIGHT_RED if _delete_mode else C.BRIGHT_GREEN
    delete_str = "ON (will delete)" if _delete_mode else "OFF (dry run)"
    cprint(f"Delete mode   : {delete_str}", delete_color, bold=True)
    cprint("=" * 70, C.BRIGHT_CYAN)

    pipeline_start = time.perf_counter()
    pipeline_start_iso = datetime.now().isoformat()

    for idx, video in enumerate(videos, 1):
        print()
        cprint(f"[{idx}/{len(videos)}] {video.name}", C.ORANGE, bold=True)

        result = mode["pipeline_fn"](str(video), yolo_model)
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

    write_json_summary({
        "started_at": pipeline_start_iso,
        "ended_at": datetime.now().isoformat(),
        "mode": mode["name"],
        "folder": folder,
        "delete_mode": _delete_mode,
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
        "qwen": {
            "frames": stats.qwen_frames,
            "seconds": round(stats.qwen_time, 2),
            "prompt_tokens": stats.qwen_prompt_tokens,
            "completion_tokens": stats.qwen_completion_tokens,
            "total_tokens": stats.qwen_total_tokens,
        },
    })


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

def main(initial_folder=None):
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

    cprint("Running preflight checks...", C.CYAN)
    check_lm_studio()

    cprint(f"[+] Loading YOLO model from: {MODEL_PATH}", C.GREEN)
    from ultralytics import YOLO
    yolo_model = YOLO(str(MODEL_PATH))

    global _delete_mode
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

            folder = _prompt_folder(pending_folder)
            pending_folder = ""   # only pre-fill on first iteration
            if folder is None:
                continue

            if not _confirm_run(mode, folder):
                continue

            _run_batch(folder, yolo_model, mode)
    except KeyboardInterrupt:
        print()

    close_logging()
    cprint("Goodbye.", C.DIM)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)