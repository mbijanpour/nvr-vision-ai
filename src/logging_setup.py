"""
================================================================================
Per-run file logging.
================================================================================

Writes everything the terminal prints into a timestamped log file, plus an
optional JSON summary at the end of the run.

Design:
  - One file per run: logs/run_YYYYMMDD_HHMMSS.log
  - ANSI escape codes are stripped before writing (they're terminal-only)
  - The file is flushed after every line, so a crash doesn't lose history
  - JSON summary sits alongside as logs/run_YYYYMMDD_HHMMSS.json

Usage:
    from src.logging_setup import init_logging, log_line, write_json_summary, close_logging

    init_logging()
    log_line("some text")          # writes to file; terminal printing is separate
    write_json_summary({...})
    close_logging()
================================================================================
"""

import json
import re
from datetime import datetime

from config.settings import LOGS_DIR, LOG_TO_FILE, LOG_JSON_SUMMARY

# Matches ANSI escape codes like \033[1m, \033[92m, \033[0m
_ANSI_RE = re.compile(r"\033\[[0-9;]*m")

_log_file = None
_log_path = None


def init_logging():
    """
    Open a new per-run log file. Safe to call multiple times; only the
    first call opens a file. Returns the path to the log file, or None
    if logging is disabled.
    """
    global _log_file, _log_path

    if not LOG_TO_FILE:
        return None
    if _log_file is not None:
        return _log_path

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_path = LOGS_DIR / f"run_{timestamp}.log"
    _log_file = open(_log_path, "w", encoding="utf-8")

    # First line of every log: when the run started.
    _log_file.write(f"# Run started at {datetime.now().isoformat()}\n")
    _log_file.flush()

    return _log_path


def log_line(text):
    """
    Write one line to the log file. ANSI escape codes are stripped.
    No-op if logging is disabled or not yet initialized.
    """
    if _log_file is None:
        return
    clean = _ANSI_RE.sub("", str(text))
    _log_file.write(clean + "\n")
    _log_file.flush()


def write_json_summary(payload):
    """
    Write a machine-readable JSON summary alongside the log file.
    Only runs if LOG_JSON_SUMMARY is True and a log file is open.
    """
    if not LOG_JSON_SUMMARY or _log_file is None or _log_path is None:
        return
    json_path = _log_path.with_suffix(".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def close_logging():
    """Flush and close the log file. Call at the end of main()."""
    global _log_file, _log_path
    if _log_file is not None:
        _log_file.write(f"# Run ended at {datetime.now().isoformat()}\n")
        _log_file.close()
        _log_file = None
        _log_path = None
        