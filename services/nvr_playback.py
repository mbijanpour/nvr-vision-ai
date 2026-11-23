"""
Dahua NVR recorded-playback service.

This module contains no Streamlit code. It is responsible for:

  - reading the NVR clock and calculating the laptop/NVR offset;
  - finding recorded clips with mediaFileFind.cgi;
  - downloading a clip through loadfile.cgi;
  - converting the proprietary .dav download to .mp4 with FFmpeg.

The dashboard calls these functions and handles all UI/state concerns.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote
from xml.etree import ElementTree as ET

import requests
import urllib3
from requests.auth import HTTPBasicAuth, HTTPDigestAuth
from urllib3.exceptions import InsecureRequestWarning

from config.settings import PLAYBACK_DIR

# NVRs on a LAN frequently use self-signed certificates or plain HTTP. These
# are local-device requests, not internet traffic.
urllib3.disable_warnings(InsecureRequestWarning)

DEFAULT_TIMEOUT = (5, 30)
DOWNLOAD_TIMEOUT = (10, 300)
CHUNK_SIZE = 1024 * 1024
FIND_PAGE_SIZE = 100
MAX_FIND_PAGES = 100
FFMPEG_TIMEOUT_SECONDS = 900

_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


class NVRPlaybackError(RuntimeError):
    """Raised when an NVR request, response, download, or conversion fails."""


# =============================================================================
# INTERNAL HELPERS
# =============================================================================


def _base_url(nvr_ip: str) -> str:
    value = str(nvr_ip).strip().rstrip("/")
    if not value:
        raise NVRPlaybackError("NVR IP/hostname is empty.")
    if not value.startswith(("http://", "https://")):
        value = f"http://{value}"
    return value


def _request(method: str, url: str, user: str, pwd: str, **kwargs: Any) -> requests.Response:
    """Perform a request with Digest auth, falling back to Basic on a 401."""
    kwargs.setdefault("timeout", DEFAULT_TIMEOUT)
    kwargs.setdefault("verify", False)
    try:
        response = requests.request(
            method,
            url,
            auth=HTTPDigestAuth(user, pwd),
            **kwargs,
        )
        if response.status_code == 401:
            response.close()
            response = requests.request(
                method,
                url,
                auth=HTTPBasicAuth(user, pwd),
                **kwargs,
            )
        response.raise_for_status()
        return response
    except requests.RequestException as exc:
        raise NVRPlaybackError(f"NVR request failed: {exc}") from exc


def _xml_root(text: str) -> ET.Element | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return None
    for element in root.iter():
        if "}" in element.tag:
            element.tag = element.tag.rsplit("}", 1)[-1]
    return root


def _first_text(text: str, tags: tuple[str, ...]) -> str | None:
    root = _xml_root(text)
    if root is not None:
        if root.tag in tags and root.text and root.text.strip():
            return root.text.strip()
        for tag in tags:
            node = root.find(f".//{tag}")
            if node is not None and node.text and node.text.strip():
                return node.text.strip()
    for tag in tags:
        match = re.search(
            rf"<{re.escape(tag)}[^>]*>\s*(.*?)\s*</{re.escape(tag)}>",
            text or "",
            re.IGNORECASE | re.DOTALL,
        )
        if match:
            value = re.sub(r"<[^>]+>", "", match.group(1)).strip()
            if value:
                return value
    return None


def _key_value(text: str, key: str) -> str | None:
    match = re.search(
        rf"^\s*{re.escape(key)}\s*=\s*(.+?)\s*$",
        text or "",
        re.IGNORECASE | re.MULTILINE,
    )
    return match.group(1).strip() if match else None


def _parse_object_id(text: str) -> str | None:
    value = _first_text(text, ("ObjectID", "Object", "ID", "Result"))
    if value and re.fullmatch(r"[\w.-]+", value):
        return value
    match = re.search(r"(?:result|object|objectid)\s*=\s*([\w.-]+)", text or "", re.IGNORECASE)
    return match.group(1).strip() if match else None


def _normalise_item(item: dict[str, Any]) -> dict[str, str]:
    lowered = {str(k).lower(): str(v).strip() for k, v in item.items()}
    return {
        "StartTime": lowered.get("starttime", ""),
        "EndTime": lowered.get("endtime", ""),
    }


def _parse_items(text: str) -> list[dict[str, str]]:
    """Parse mediaFileFind items from XML or Dahua key=value responses."""
    text = text or ""
    items: list[dict[str, str]] = []
    root = _xml_root(text)

    if root is not None:
        nodes = root.findall(".//Item")
        if root.tag == "Item":
            nodes.insert(0, root)
        for node in nodes:
            fields: dict[str, str] = {}
            for child in node.iter():
                tag = child.tag.rsplit("}", 1)[-1]
                if child is node or not child.text:
                    continue
                if tag in ("StartTime", "EndTime"):
                    fields[tag] = child.text.strip()
            if fields.get("StartTime") and fields.get("EndTime"):
                items.append(_normalise_item(fields))

    if not items:
        grouped: dict[str, dict[str, str]] = {}
        for line in text.splitlines():
            match = re.match(
                r"\s*items\[(\d+)\]\.([A-Za-z0-9_]+)\s*=\s*(.*?)\s*$",
                line,
                re.IGNORECASE,
            )
            if match:
                grouped.setdefault(match.group(1), {})[match.group(2)] = match.group(3)
        for fields in grouped.values():
            normalised = _normalise_item(fields)
            if normalised["StartTime"] and normalised["EndTime"]:
                items.append(normalised)

    if not items:
        starts = re.findall(r"<StartTime[^>]*>\s*(.*?)\s*</StartTime>", text, re.IGNORECASE | re.DOTALL)
        ends = re.findall(r"<EndTime[^>]*>\s*(.*?)\s*</EndTime>", text, re.IGNORECASE | re.DOTALL)
        for start_value, end_value in zip(starts, ends):
            start_value, end_value = start_value.strip(), end_value.strip()
            if start_value and end_value:
                items.append({"StartTime": start_value, "EndTime": end_value})

    return items


def _parse_found(text: str) -> int | None:
    value = _first_text(text, ("Found", "Count"))
    if value is not None and value.isdigit():
        return int(value)
    match = re.search(r"\bfound\s*=\s*(\d+)", text or "", re.IGNORECASE)
    return int(match.group(1)) if match else None


def _datetime_from_text(value: str) -> datetime:
    cleaned = str(value).strip().replace("T", " ")
    match = re.search(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})", cleaned)
    if match:
        cleaned = match.group(1)
    try:
        return datetime.strptime(cleaned, _TIME_FORMAT)
    except ValueError as exc:
        raise NVRPlaybackError(f"Unrecognised NVR timestamp: {value!r}") from exc


def _format_datetime(value: datetime) -> str:
    return value.strftime(_TIME_FORMAT)


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "clip"


def _parse_hhmm(value: str) -> tuple[int, int]:
    """
    Parse a 24-hour "HH:MM" string into (hour, minute).

    Raises:
        NVRPlaybackError: malformed text or an out-of-range clock value.
    """
    parts = str(value).strip().split(":")
    if len(parts) != 2:
        raise NVRPlaybackError(f"Invalid time format {value!r}. Use HH:MM.")
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except (TypeError, ValueError) as exc:
        raise NVRPlaybackError(f"Invalid time format {value!r}. Use HH:MM.") from exc
    if not (0 <= hour < 24 and 0 <= minute < 60):
        raise NVRPlaybackError(f"Time out of range: {value!r}")
    return hour, minute


def _create_find_object(base_url: str, user: str, pwd: str) -> str:
    url = f"{base_url}/cgi-bin/mediaFileFind.cgi?action=factory.create"
    with _request("GET", url, user, pwd) as response:
        object_id = _parse_object_id(response.text)
    if not object_id:
        raise NVRPlaybackError("The NVR did not return a mediaFileFind object ID.")
    return object_id


def _find_file(
    base_url: str,
    object_id: str,
    channel: int,
    nvr_start: datetime,
    nvr_end: datetime,
    user: str,
    pwd: str,
) -> None:
    start = quote(_format_datetime(nvr_start), safe=":")
    end = quote(_format_datetime(nvr_end), safe=":")
    url = (
        f"{base_url}/cgi-bin/mediaFileFind.cgi?action=findFile"
        f"&object={quote(object_id)}&condition.Channel={int(channel)}"
        f"&condition.StartTime={start}&condition.EndTime={end}"
        "&condition.Types[0]=dav"
    )
    with _request("GET", url, user, pwd):
        pass


def _find_next_page(base_url: str, object_id: str, user: str, pwd: str) -> str:
    url = (
        f"{base_url}/cgi-bin/mediaFileFind.cgi?action=findNextFile"
        f"&object={quote(object_id)}&count={FIND_PAGE_SIZE}"
    )
    with _request("GET", url, user, pwd) as response:
        return response.text


def _destroy_find_object(base_url: str, object_id: str, user: str, pwd: str) -> None:
    url = (
        f"{base_url}/cgi-bin/mediaFileFind.cgi?action=destroy"
        f"&object={quote(object_id)}"
    )
    try:
        with _request("GET", url, user, pwd):
            pass
    except Exception:
        pass


# =============================================================================
# PUBLIC API
# =============================================================================


def get_nvr_time_offset(nvr_ip: str, user: str, pwd: str) -> float:
    """
    Return the NVR clock minus the laptop clock, in seconds.
    Aggressively parses any Dahua time format. Falls back to 0 offset if unreadable.
    """
    base_url = _base_url(nvr_ip)
    url = f"{base_url}/cgi-bin/global.cgi?action=getCurrentTime"
    
    try:
        with _request("GET", url, user, pwd) as response:
            text = response.text.strip()
    except Exception:
        # If the NVR doesn't even have this endpoint, just use local time.
        return 0.0

    time_text = None
    
    # Attempt 1: Standard XML parsing
    time_text = _first_text(text, ("Time", "CurrentTime"))
    
    # Attempt 2: Dahua key=value format (e.g., result=2026-11-14 15:30:00)
    if not time_text:
        match = re.search(r"(?:result|time)\s*=\s*(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})", text, re.IGNORECASE)
        if match:
            time_text = match.group(1)
            
    # Attempt 3: Raw date string
    if not time_text:
        match = re.search(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})", text)
        if match:
            time_text = match.group(1)

    # If we still couldn't find it, just return 0 offset rather than crashing the whole search
    if not time_text:
        return 0.0

    try:
        nvr_now = _datetime_from_text(time_text)
        return (nvr_now - datetime.now()).total_seconds()
    except Exception:
        return 0.0


def find_recordings(
    nvr_ip: str,
    channel: int,
    date_str: str,
    user: str,
    pwd: str,
    start_time: str | None = None,  # "HH:MM"
    end_time: str | None = None,    # "HH:MM"
) -> list[dict[str, str]]:
    """
    Find recordings for one channel, one local calendar date, and an optional
    local time window.

    Args:
        start_time: "HH:MM" local clock time; None or "" means 00:00.
        end_time:   "HH:MM" local clock time; None or "" means the end of the
                    day. "23:59" is treated as 23:59:59 so a full-day search
                    still covers the final minute.

    Raises:
        NVRPlaybackError: invalid date, channel, or time window.
    """
    try:
        local_day = datetime.strptime(str(date_str), "%Y-%m-%d")
    except ValueError as exc:
        raise NVRPlaybackError(f"Invalid date {date_str!r}; expected YYYY-MM-DD.") from exc

    channel = int(channel)
    if channel < 1:
        raise NVRPlaybackError("Channel must be at least 1.")

    if start_time not in (None, ""):
        start_hour, start_minute = _parse_hhmm(start_time)
        local_start = local_day.replace(
            hour=start_hour, minute=start_minute, second=0, microsecond=0
        )
    else:
        local_start = local_day.replace(hour=0, minute=0, second=0, microsecond=0)

    if end_time not in (None, ""):
        end_hour, end_minute = _parse_hhmm(end_time)
        end_second = 59 if (end_hour, end_minute) == (23, 59) else 0
        local_end = local_day.replace(
            hour=end_hour, minute=end_minute, second=end_second, microsecond=0
        )
    else:
        local_end = local_day.replace(hour=23, minute=59, second=59, microsecond=0)

    if local_end <= local_start:
        raise NVRPlaybackError(
            f"End time {local_end:%H:%M:%S} must be after start time {local_start:%H:%M:%S}."
        )

    base_url = _base_url(nvr_ip)
    offset = timedelta(seconds=get_nvr_time_offset(nvr_ip, user, pwd))
    nvr_start = local_start + offset
    nvr_end = local_end + offset

    object_id = _create_find_object(base_url, user, pwd)
    clips: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    try:
        _find_file(base_url, object_id, channel, nvr_start, nvr_end, user, pwd)

        for _ in range(MAX_FIND_PAGES):
            page_text = _find_next_page(base_url, object_id, user, pwd)
            page_items = _parse_items(page_text)
            if not page_items:
                break

            new_items = 0
            for item in page_items:
                try:
                    item_start = _datetime_from_text(item["StartTime"])
                    item_end = _datetime_from_text(item["EndTime"])
                except NVRPlaybackError:
                    continue

                local_item_start = item_start - offset
                local_item_end = item_end - offset
                key = (_format_datetime(local_item_start), _format_datetime(local_item_end))
                if key in seen:
                    continue
                seen.add(key)
                clips.append({"start": key[0], "end": key[1]})
                new_items += 1

            found = _parse_found(page_text)
            if found == 0 or new_items == 0:
                break
    finally:
        _destroy_find_object(base_url, object_id, user, pwd)

    clips.sort(key=lambda item: (item["start"], item["end"]))
    return clips


def download_and_convert(
    nvr_ip: str,
    channel: int,
    start_time: str,
    end_time: str,
    user: str,
    pwd: str,
) -> Path:
    """
    Download a local-time clip and convert it to MP4.
    """
    channel = int(channel)
    if channel < 1:
        raise NVRPlaybackError("Channel must be at least 1.")

    local_start = _datetime_from_text(start_time)
    local_end = _datetime_from_text(end_time)
    if local_end <= local_start:
        raise NVRPlaybackError("Clip end time must be after its start time.")

    base_url = _base_url(nvr_ip)
    offset = timedelta(seconds=get_nvr_time_offset(nvr_ip, user, pwd))
    nvr_start = local_start + offset
    nvr_end = local_end + offset

    PLAYBACK_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"nvr{channel}_{_safe_filename(_format_datetime(local_start))}_{_safe_filename(_format_datetime(local_end))}"
    dav_path = PLAYBACK_DIR / f"{stem}.dav"
    part_path = PLAYBACK_DIR / f"{stem}.dav.part"
    mp4_path = PLAYBACK_DIR / f"{stem}.mp4"

    start_q = quote(_format_datetime(nvr_start), safe=":")
    end_q = quote(_format_datetime(nvr_end), safe=":")
    url = (
        f"{base_url}/cgi-bin/loadfile.cgi?action=startLoad"
        f"&channel={channel}&startTime={start_q}&endTime={end_q}"
    )

    try:
        part_path.unlink(missing_ok=True)
        with _request("GET", url, user, pwd, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
            content_type = (response.headers.get("Content-Type") or "").lower()
            if "text/html" in content_type:
                raise NVRPlaybackError("The NVR returned an HTML page instead of a video stream.")
            with part_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        handle.write(chunk)

        if not part_path.exists() or part_path.stat().st_size == 0:
            raise NVRPlaybackError("The NVR returned an empty playback file.")

        with part_path.open("rb") as handle:
            head = handle.read(32).lstrip()
        if head.startswith(b"<"):
            raise NVRPlaybackError("The NVR returned an XML/text error instead of a .dav stream.")

        part_path.replace(dav_path)

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise NVRPlaybackError(
                "FFmpeg was not found on PATH. Install FFmpeg or add its bin directory to PATH."
            )

        try:
            completed = subprocess.run(
                [ffmpeg, "-y", "-i", str(dav_path), "-c:v", "copy", "-an", str(mp4_path)],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=FFMPEG_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise NVRPlaybackError("FFmpeg timed out while converting the playback clip.") from exc

        if completed.returncode != 0:
            stderr_tail = (completed.stderr or "").strip()[-1200:]
            raise NVRPlaybackError(f"FFmpeg conversion failed: {stderr_tail}")

        if not mp4_path.exists() or mp4_path.stat().st_size == 0:
            raise NVRPlaybackError("FFmpeg did not produce a valid MP4 file.")

        dav_path.unlink(missing_ok=True)
        return mp4_path
    except Exception:
        part_path.unlink(missing_ok=True)
        if mp4_path.exists() and mp4_path.stat().st_size == 0:
            mp4_path.unlink(missing_ok=True)
        raise


__all__ = [
    "NVRPlaybackError",
    "get_nvr_time_offset",
    "find_recordings",
    "download_and_convert",
]