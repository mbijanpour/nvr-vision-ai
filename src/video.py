"""
================================================================================
Video I/O helpers: duration probing and frame streaming.
================================================================================

The pipeline never writes frames to disk. Instead, ffmpeg streams a
concatenated sequence of JPEGs to stdout, and Python parses that stream
in memory. This avoids tempfile churn and works reliably regardless of
where the script is run from.
================================================================================
"""

import shutil
import subprocess


def get_video_duration(video_path):
    """
    Return the duration of a video in seconds using ffprobe.

    Args:
        video_path (str): Full path to the video file.

    Returns:
        float: Duration in seconds, or None if ffprobe is missing or fails.
    """
    if shutil.which("ffprobe") is None:
        return None
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                video_path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return float(result.stdout.strip())
    except Exception:
        return None


def stream_frames(video_path, num_frames, interval, width):
    """
    Yield JPEG-encoded frames directly from ffmpeg's stdout.

    Runs ffmpeg with '-f image2pipe -vcodec mjpeg -', which produces a
    continuous stream of concatenated JPEG images on stdout. Each JPEG
    starts with 0xFF 0xD8 (SOI) and ends with 0xFF 0xD9 (EOI).

    We read the stream in 64 KB chunks, scan for SOI/EOI pairs, and yield
    each complete JPEG as raw bytes. No disk writes, no temp files.

    Args:
        video_path (str): Full path to the source video.
        num_frames (int): Maximum number of frames to extract.
        interval (float): Seconds between sampled frames.
        width (int): Target frame width in pixels (height auto-scales).

    Yields:
        bytes: Raw JPEG bytes for one frame.
    """
    # fps=1/{interval} -> one frame every `interval` seconds
    # scale={width}:-2 -> resize to width, height rounded to nearest even
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg was not found on PATH. Install FFmpeg (https://www.gyan.dev/ffmpeg/builds/) "
            "and ensure both ffmpeg and ffprobe are available."
        )
    vf = f"fps=1/{interval},scale={width}:-2"

    command = [
        "ffmpeg",
        "-hide_banner", "-loglevel", "error",
        "-i", video_path,
        "-vf", vf,
        "-frames:v", str(num_frames),
        "-q:v", "2",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-",
    ]

    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=10**7,   # 10 MB — avoids tiny reads
    )

    SOI = b"\xff\xd8"   # JPEG start-of-image marker
    EOI = b"\xff\xd9"   # JPEG end-of-image marker
    buffer = b""

    try:
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                break  # ffmpeg closed stdout -> no more frames
            buffer += chunk

            # Extract every complete JPEG currently in the buffer.
            while True:
                start = buffer.find(SOI)
                if start == -1:
                    # No SOI yet. Keep only the last byte in case an SOI
                    # straddles the boundary between two reads.
                    if len(buffer) > 1:
                        buffer = buffer[-1:]
                    break

                end = buffer.find(EOI, start + 2)
                if end == -1:
                    # Incomplete JPEG — wait for more data.
                    buffer = buffer[start:]
                    break

                # Complete JPEG. Yield it and trim.
                yield buffer[start:end + 2]
                buffer = buffer[end + 2:]
    finally:
        # Always clean up the subprocess, even if the caller breaks early.
        try:
            proc.stdout.close()
        except Exception:
            pass
        # Bound the wait so a hung ffmpeg can't wedge the whole batch.
        # 5s is far longer than a healthy ffmpeg needs after stdout closes.
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass