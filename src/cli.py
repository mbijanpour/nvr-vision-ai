"""
================================================================================
Entry point: CLI driver for the CCTV two-stage human detection pipeline.
================================================================================

Run:
    python -m src.cli <path_to_folder>

Or from any directory:
    python <full_path_to>\src\cli.py <path_to_folder>

The pipeline:
  1. Prints a banner
  2. Preflights LM Studio (fail-fast if the server or model is missing)
  3. Loads YOLO once from the resolved MODEL_PATH
  4. Iterates over videos, running the two-stage check on each
  5. Prints a results summary and performance analytics

Safety:
  - DELETE_FILES = False by default (see config/settings.py)
  - Any analysis failure keeps the file
================================================================================
"""

# ---- Ensure the project root is on sys.path --------------------------------
# This lets the script be run either as `python -m src.cli` from the project
# root, or as `python <full_path>\src\cli.py` from anywhere.
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
# -----------------------------------------------------------------------------

import os
import time

from config.settings import (
    LM_STUDIO_MODEL,
    YOLO_CONF_THRESHOLD,
    DELETE_FILES,
    MODEL_PATH,
)
from src.analytics import stats
from src.banner import C, cprint, section_header, print_banner
from src.pipeline import check_video_two_stage, find_videos
from src.vlm import check_lm_studio


def main(folder_path):
    """
    Entry point: banner, preflight, YOLO load, per-video loop, summary.

    Args:
        folder_path (str): Folder containing video files to scan.
    """
    # --- Startup banner --------------------------------------------------
    print_banner()

    # --- Fail-fast: model file present? ----------------------------------
    if MODEL_PATH is None:
        cprint("ERROR: Could not find the YOLO model file.", C.BRIGHT_RED, bold=True)
        cprint(f"  Looked for: {os.path.basename(str(_PROJECT_ROOT))}/yolov8n.pt",
               C.YELLOW)
        cprint(f"  Also tried: {_PROJECT_ROOT}/models/yolov8n.pt", C.YELLOW)
        cprint("  Place yolov8n.pt next to the script or in a models/ folder.",
               C.YELLOW)
        sys.exit(1)

    # --- Fail-fast: LM Studio up and model loaded? -----------------------
    cprint("Running preflight checks...", C.CYAN)
    check_lm_studio()

    # --- Target folder ---------------------------------------------------
    folder = Path(folder_path)
    if not folder.is_dir():
        cprint(f"ERROR: '{folder_path}' is not a folder.", C.BRIGHT_RED)
        sys.exit(1)

    videos = find_videos(folder)
    if not videos:
        cprint(f"No video files found in {folder_path}", C.YELLOW)
        sys.exit(1)

    # --- Load YOLO once and reuse it for every video ---------------------
    cprint(f"Loading YOLO model from: {MODEL_PATH}", C.CYAN)
    from ultralytics import YOLO
    yolo_model = YOLO(str(MODEL_PATH))

    # --- Run header ------------------------------------------------------
    print()
    cprint(f"Found {len(videos)} video(s) in {folder_path}",
           C.BRIGHT_WHITE, bold=True)
    cprint(f"Qwen model    : {LM_STUDIO_MODEL}", C.MAGENTA)
    cprint(f"YOLO model    : {MODEL_PATH.name} (conf >= {YOLO_CONF_THRESHOLD})",
           C.BLUE)
    delete_mode_str = "ON (will delete)" if DELETE_FILES else "OFF (dry run)"
    delete_mode_color = C.BRIGHT_RED if DELETE_FILES else C.BRIGHT_GREEN
    cprint(f"Delete mode   : {delete_mode_str}", delete_mode_color, bold=True)
    cprint("=" * 70, C.BRIGHT_CYAN)

    # --- Result buckets --------------------------------------------------
    kept = []       # human confirmed -> keep
    deleted = []    # no human -> deleted (or would be)
    failed = []     # analysis failed -> kept for safety

    pipeline_start = time.perf_counter()

    for idx, video in enumerate(videos, 1):
        print()
        cprint(f"[{idx}/{len(videos)}] {video.name}", C.ORANGE, bold=True)

        result = check_video_two_stage(str(video), yolo_model)
        stats.videos_processed += 1

        if result is True:
            cprint("  RESULT: HUMAN CONFIRMED -> KEEP", C.BRIGHT_GREEN, bold=True)
            kept.append(video.name)

        elif result is False:
            cprint("  RESULT: NO HUMAN -> DELETE CANDIDATE",
                   C.BRIGHT_RED, bold=True)
            if DELETE_FILES:
                try:
                    os.remove(video)
                    cprint(f"  ACTION: Deleted '{video.name}'", C.BRIGHT_RED)
                    deleted.append(video.name)
                except Exception as e:
                    cprint(f"  ERROR deleting: {e}", C.RED)
                    failed.append(video.name)
            else:
                cprint("  ACTION: Would delete (dry run)", C.YELLOW)
                deleted.append(video.name)

        else:
            cprint("  RESULT: Analysis failed -> KEEPING for safety",
                   C.YELLOW, bold=True)
            failed.append(video.name)

    pipeline_elapsed = time.perf_counter() - pipeline_start

    # --- Results summary -------------------------------------------------
    print()
    section_header("RESULTS SUMMARY")
    cprint(f"Total videos processed  : {len(videos)}", C.WHITE)
    cprint(f"Kept (human confirmed)  : {len(kept)}", C.BRIGHT_GREEN)
    label = "Deleted" if DELETE_FILES else "Would delete"
    label_color = C.BRIGHT_RED if DELETE_FILES else C.YELLOW
    cprint(f"{label} (no human)  : {len(deleted)}", label_color)
    cprint(f"Failed / kept for safety: {len(failed)}", C.YELLOW)

    if kept:
        cprint("\nKEPT:", C.BRIGHT_GREEN, bold=True)
        for name in kept:
            cprint(f"  + {name}", C.GREEN)

    if deleted:
        header = "DELETED" if DELETE_FILES else "WOULD DELETE"
        header_color = C.BRIGHT_RED if DELETE_FILES else C.YELLOW
        cprint(f"\n{header}:", header_color, bold=True)
        for name in deleted:
            cprint(f"  - {name}", header_color)

    if failed:
        cprint("\nFAILED (kept for safety):", C.YELLOW, bold=True)
        for name in failed:
            cprint(f"  ? {name}", C.YELLOW)

    # --- Performance analytics -------------------------------------------
    print()
    stats.report()
    print()
    cprint(f"Total wall-clock time   : {pipeline_elapsed:.2f}s "
           f"(includes ffmpeg, I/O, and video switching)",
           C.BRIGHT_WHITE, bold=True)
    print()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        cprint("Usage: python -m src.cli <path_to_folder>", C.YELLOW)
        cprint("   Or: python <full_path>\\src\\cli.py <path_to_folder>", C.YELLOW)
        sys.exit(1)
    main(sys.argv[1])