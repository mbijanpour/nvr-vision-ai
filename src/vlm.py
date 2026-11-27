"""
================================================================================
Stage 2: Qwen VLM confirmation + LM Studio preflight check.
================================================================================

Three modes:
  1. check_lm_studio()        — fail-fast startup check
  2. qwen_confirm_person()    — Yes/No person presence (person mode)
     qwen_classify_gender()   — Female/Male/None (female mode)
     qwen_classify_male()     — Male/Female/None (male mode)
================================================================================
"""

import base64
import sys
import time

import requests

from config.settings import (
    LM_STUDIO_URL,
    LM_STUDIO_HEALTH_URL,
    VLM_PROMPT_PERSON,
    VLM_PROMPT_GENDER,
    VLM_PROMPT_MALE,
    VLM_MAX_TOKENS_PERSON,
    VLM_MAX_TOKENS_GENDER,
    VLM_MAX_TOKENS_MALE,
    VLM_STOP,
)
import config.settings as settings
from src.analytics import stats
from src.banner import C, cprint


def _lm_studio_models(timeout):
    """Fetch the model ids LM Studio currently reports. May raise."""
    r = requests.get(LM_STUDIO_HEALTH_URL, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return [m.get("id", "") for m in data.get("data", [])]


def check_lm_studio_status(timeout=2.5):
    """
    Non-exiting LM Studio health check for the dashboard.

    Returns:
        (online, message): online is True when the health endpoint responds
        and at least one model is loaded. The message names the configured
        model when it is present, otherwise lists what is loaded.
    """
    try:
        available = _lm_studio_models(timeout)
    except Exception as exc:
        return False, f"Offline ({exc.__class__.__name__})"

    target = settings.LM_STUDIO_MODEL.lower()
    if any(target in model.lower() for model in available):
        return True, f"Online ({settings.LM_STUDIO_MODEL})"
    if available:
        return True, f"Online (Loaded: {', '.join(available)})"
    return False, "LM Studio server running, but no model is loaded."


def check_lm_studio_model(model_name, timeout=2.5):
    """
    Non-exiting check that a specific model is loaded.

    Matching is the same case-insensitive substring rule used by the CLI
    preflight, so the dashboard cannot disagree with `python -m src.cli`.
    """
    target = str(model_name or "").lower()
    try:
        available = _lm_studio_models(timeout)
    except Exception as exc:
        return False, f"LM Studio offline ({exc.__class__.__name__})"

    if not available:
        return False, "LM Studio is running but no model is loaded."
    if target and any(target in model.lower() for model in available):
        return True, f"Loaded in LM Studio ({model_name})"
    return (
        False,
        f"`{model_name}` is not loaded. Loaded: {', '.join(available)}",
    )


def check_lm_studio():
    """Verify LM Studio is running and the vision model is loaded."""
    ok, message = check_lm_studio_model(settings.LM_STUDIO_MODEL, timeout=5)
    if not ok:
        if message.startswith("LM Studio offline (ConnectionError)"):
            cprint("ERROR: Cannot reach LM Studio.", C.BRIGHT_RED, bold=True)
            cprint(f"  Tried: {LM_STUDIO_HEALTH_URL}", C.YELLOW)
        elif message.startswith("LM Studio offline ("):
            cprint(f"ERROR: LM Studio preflight failed: {message}",
                   C.BRIGHT_RED, bold=True)
        else:
            cprint("ERROR: Required model not loaded in LM Studio.",
                   C.BRIGHT_RED, bold=True)
            cprint(f"  Looking for : {settings.LM_STUDIO_MODEL}", C.YELLOW)
            cprint(f"  {message}", C.YELLOW)
        sys.exit(1)

    cprint(f"[+] LM Studio OK  ({settings.LM_STUDIO_MODEL})", C.BRIGHT_GREEN)


def _post_to_qwen(jpeg_bytes, prompt, max_tokens):
    """
    Shared HTTP plumbing for all Qwen modes.

    Returns:
        tuple: (answer_text or None, elapsed_seconds)
    """
    try:
        b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
    except Exception as e:
        cprint(f"    base64 encode error: {e}", C.RED)
        return (None, 0.0)

    payload = {
        "model": settings.LM_STUDIO_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }],
        "max_tokens": max_tokens,
        "stop": VLM_STOP,
        "temperature": 0,
    }

    t0 = time.perf_counter()
    counted = False
    try:
        r = requests.post(LM_STUDIO_URL, json=payload, timeout=120)
        r.raise_for_status()
        elapsed = time.perf_counter() - t0
        stats.qwen_frames += 1
        stats.qwen_time += elapsed
        counted = True

        data = r.json()
        answer = data["choices"][0]["message"]["content"].strip()

        # Capture token usage. LM Studio returns a `usage` object with
        # prompt_tokens, completion_tokens, and total_tokens. Fall back
        # to derived totals if any field is missing, so the counters
        # always reflect the best available data.
        usage = data.get("usage", {})
        prompt_t = usage.get("prompt_tokens", 0)
        completion_t = usage.get("completion_tokens", 0)
        total_t = usage.get("total_tokens", prompt_t + completion_t)

        stats.qwen_prompt_tokens += prompt_t
        stats.qwen_completion_tokens += completion_t
        stats.qwen_total_tokens += total_t

        return (answer, elapsed)
    except Exception as e:
        elapsed = time.perf_counter() - t0
        # If the request never reached the "counted" line above (network
        # failure, timeout, HTTP error), still account for the wall time
        # so the analytics summary doesn't under-report Qwen cost.
        if not counted:
            stats.qwen_time += elapsed
        cprint(f"    Qwen API error ({elapsed:.2f}s): {e}", C.RED)
        return (None, elapsed)


def qwen_confirm_person(jpeg_bytes):
    """
    Person mode: yes/no on whether a person is present.

    Returns:
        tuple: (is_person or None, elapsed_seconds)
    """
    answer, elapsed = _post_to_qwen(
        jpeg_bytes, VLM_PROMPT_PERSON, VLM_MAX_TOKENS_PERSON
    )
    if answer is None:
        return (None, elapsed)
    # Exact-leading-token match ("yes" / "no"), robust to trailing
    # punctuation like "Yes." or "Yes!". Substring matching ("yes" in
    # answer) would misread hypothetical longer answers such as
    # "No -- yes I'm certain" as a positive, though VLM_MAX_TOKENS_PERSON=1
    # currently prevents that case.
    cleaned = answer.strip().strip(".!,").strip().lower()
    if not cleaned:
        # Empty/whitespace response is ambiguous — treat as failure so
        # the caller keeps the file (fail-safe).
        return (None, elapsed)
    return (cleaned.startswith("yes"), elapsed)


def _parse_gender_answer(answer):
    """
    Shared parsing for both gender modes.

    Maps the raw Qwen response to one of three canonical labels:
        "Female", "Male", or "None".

    ORDER MATTERS: check "female" BEFORE "male", because "female"
    contains "male" as a substring. Reversed order would misread every
    Female answer as Male.
    """
    low = answer.lower()
    if any(w in low for w in ("female", "woman", "girl", "lady")):
        return "Female"
    if any(w in low for w in ("male", "man", "boy", "guy")):
        return "Male"
    return "None"


def qwen_classify_gender(jpeg_bytes):
    """
    Female mode: classify using the female-focused prompt.

    The prompt asks "is ANY woman or girl visible?" so a mixed frame
    (man + woman) answers Female, which keeps the video under the
    any-female-wins policy.

    Returns:
        tuple: ("Female" | "Male" | "None" | None, elapsed_seconds)
    """
    answer, elapsed = _post_to_qwen(
        jpeg_bytes, VLM_PROMPT_GENDER, VLM_MAX_TOKENS_GENDER
    )
    if answer is None:
        return (None, elapsed)
    return (_parse_gender_answer(answer), elapsed)


def qwen_classify_male(jpeg_bytes):
    """
    Male mode: classify using the male-focused prompt.

    The prompt asks "is ANY man or boy visible?" so a mixed frame
    (man + woman) answers Male, which keeps the video under the
    any-male-wins policy.

    Returns:
        tuple: ("Female" | "Male" | "None" | None, elapsed_seconds)
    """
    answer, elapsed = _post_to_qwen(
        jpeg_bytes, VLM_PROMPT_MALE, VLM_MAX_TOKENS_MALE
    )
    if answer is None:
        return (None, elapsed)
    return (_parse_gender_answer(answer), elapsed)