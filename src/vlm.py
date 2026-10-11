"""
================================================================================
Stage 2: Qwen VLM confirmation + LM Studio preflight check.
================================================================================

Two responsibilities:
  1. check_lm_studio()     — fail-fast startup check
  2. qwen_confirm_person() — send one frame to the VLM and get a Yes/No

The VLM runs via LM Studio's OpenAI-compatible chat completions endpoint.
================================================================================
"""

import base64
import sys
import time

import requests

from config.settings import (
    LM_STUDIO_MODEL,
    LM_STUDIO_URL,
    LM_STUDIO_HEALTH_URL,
    VLM_PROMPT,
    VLM_MAX_TOKENS,
    VLM_STOP,
)
from src.analytics import stats
from src.banner import C, cprint


def check_lm_studio():
    """
    Verify that LM Studio's local server is running and that the required
    vision model is loaded. Exits the script with a clear error if not.

    This is a fail-fast check. It runs before any videos are processed,
    so a missing server cannot silently mark every video as "failed".
    """
    try:
        r = requests.get(LM_STUDIO_HEALTH_URL, timeout=5)
        r.raise_for_status()
        data = r.json()
        available = [m.get("id", "") for m in data.get("data", [])]
    except requests.exceptions.ConnectionError:
        cprint("ERROR: Cannot reach LM Studio.", C.BRIGHT_RED, bold=True)
        cprint(f"  Tried: {LM_STUDIO_HEALTH_URL}", C.YELLOW)
        cprint("  LM Studio's local server does not appear to be running.", C.YELLOW)
        cprint("", C.RESET)
        cprint("  To fix:", C.BRIGHT_WHITE, bold=True)
        cprint("    1. Open LM Studio", C.WHITE)
        cprint("    2. Load a vision model (e.g. Qwen2.5-VL-7B)", C.WHITE)
        cprint("    3. Go to the 'Local Server' tab and click 'Start Server'", C.WHITE)
        cprint("    4. Run this script again", C.WHITE)
        sys.exit(1)
    except Exception as e:
        cprint(f"ERROR: LM Studio preflight failed: {e}", C.BRIGHT_RED, bold=True)
        sys.exit(1)

    # Prefix match so quant suffixes don't break the check.
    matched = any(LM_STUDIO_MODEL.lower() in m.lower() for m in available)

    if not matched:
        cprint("ERROR: Required model not loaded in LM Studio.",
               C.BRIGHT_RED, bold=True)
        cprint(f"  Looking for : {LM_STUDIO_MODEL}", C.YELLOW)
        cprint(f"  Available   : {available}", C.YELLOW)
        cprint("", C.RESET)
        cprint("  To fix:", C.BRIGHT_WHITE, bold=True)
        cprint(f"    Load '{LM_STUDIO_MODEL}' in LM Studio's Local Server tab.",
               C.WHITE)
        sys.exit(1)

    cprint(f"[+] LM Studio OK  ({LM_STUDIO_MODEL})", C.BRIGHT_GREEN)


def qwen_confirm_person(jpeg_bytes):
    """
    Send a JPEG frame to Qwen (via LM Studio) and ask if a person is present.

    Args:
        jpeg_bytes (bytes): Raw JPEG bytes for the frame.

    Returns:
        tuple: (is_person, elapsed_seconds)
            is_person (bool or None): True/False for a clear answer,
                or None if the API call or response parse failed.
            elapsed_seconds (float): Wall time spent in the API call.
    """
    # Encode the raw JPEG as base64 for the data URL.
    try:
        b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
    except Exception as e:
        cprint(f"    base64 encode error: {e}", C.RED)
        return None, 0.0

    payload = {
        "model": LM_STUDIO_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": VLM_PROMPT},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }],
        "max_tokens": VLM_MAX_TOKENS,
        "stop": VLM_STOP,
        "temperature": 0,   # deterministic output
    }

    t0 = time.perf_counter()
    try:
        r = requests.post(LM_STUDIO_URL, json=payload, timeout=120)
        r.raise_for_status()
        elapsed = time.perf_counter() - t0

        stats.qwen_frames += 1
        stats.qwen_time += elapsed

        answer = r.json()["choices"][0]["message"]["content"].strip().lower()
        return ("yes" in answer), elapsed
    except Exception as e:
        elapsed = time.perf_counter() - t0
        cprint(f"    Qwen API error ({elapsed:.2f}s): {e}", C.RED)
        return None, elapsed