r"""
================================================================================
Per-run file logging.
================================================================================

Writes everything the terminal prints into a timestamped log file, plus an
optional JSON summary at the end of the run.

Layout (three top-level directories under logs/):

    logs\
    ├── last_folder\               Remembered folder path (.last_folder)
    ├── matches\                   Mode 5 match crops, one subfolder per run
    └── run_logs\                  THIS MODULE writes here
        ├── run_YYYYMMDD_HHMMSS.log
        └── run_YYYYMMDD_HHMMSS.json

Design:
  - One .log file per run: run_logs/run_YYYYMMDD_HHMMSS.log
  - ANSI escape codes are stripped before writing (they're terminal-only)
  - The file is flushed after every line, so a crash doesn't lose history
  - JSON summary sits alongside the .log file (same stem, .json suffix)
================================================================================
"""

import json
import re
from datetime import datetime

from config.settings import RUN_LOGS_DIR, LOG_TO_FILE, LOG_JSON_SUMMARY

# Matches ANSI escape codes like \033[1m, \033[92m, \033[0m
_ANSI_RE = re.compile(r"\033\[[0-9;]*m")

_log_file = None
_log_path = None


def init_logging():
    """
    Open a new per-run log file under RUN_LOGS_DIR. Safe to call multiple
    times; only the first call opens a file.

    Creates the run_logs/ directory if it doesn't exist yet (including
    the logs/ parent).

    Returns:
        Path or None: The path to the log file, or None if logging is
            disabled via LOG_TO_FILE.
    """
    global _log_file, _log_path

    if not LOG_TO_FILE:
        return None
    if _log_file is not None:
        return _log_path

    RUN_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_path = RUN_LOGS_DIR / f"run_{timestamp}.log"
    _log_file = open(_log_path, "w", encoding="utf-8")

    # First line of every log: when the run started.
    _log_file.write(f"# Run started at {datetime.now().isoformat()}\n")
    _log_file.flush()

    return _log_path


def log_line(text):
    """
    Write one line to the log file. ANSI escape codes are stripped.

    No-op if logging is disabled or init_logging() has not been called.

    Args:
        text (str): The line to write. A newline is appended automatically.
    """
    if _log_file is None:
        return
    clean = _ANSI_RE.sub("", str(text))
    _log_file.write(clean + "\n")
    _log_file.flush()


def write_json_summary(payload):
    """
    Write a machine-readable JSON summary alongside the log file.

    Only runs if LOG_JSON_SUMMARY is True and a log file is open. The
    output path mirrors the log file: same directory (run_logs/), same
    stem, .json extension.

    Args:
        payload (dict): A JSON-serializable dict describing the run.
    """
    if not LOG_JSON_SUMMARY or _log_file is None or _log_path is None:
        return
    json_path = _log_path.with_suffix(".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def close_logging():
    """
    Flush and close the log file. Call at the end of main().

    Safe to call multiple times. Writes a final "Run ended at ..." line
    before closing, so the log always has a clean stop marker.
    """
    global _log_file, _log_path
    if _log_file is not None:
        _log_file.write(f"# Run ended at {datetime.now().isoformat()}\n")
        _log_file.close()
        _log_file = None
        _log_path = None