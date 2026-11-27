"""
================================================================================
Shared runtime hooks for batch pipeline runs.
================================================================================

The CLI and the Streamlit dashboard drive the same pipeline functions. This
module is the single place where that boundary is defined:

  - on_log      : where human-readable progress lines go
  - on_frame    : optional live-preview hook (PIL image + detections)
  - cancel_event: cooperative cancellation between frames and videos
  - delete_mode : explicit per-run delete override
  - crop_quality: JPEG quality for saved crops

Defaults reproduce the historical CLI behaviour exactly (banner.cprint,
global delete mode, quality 90).
================================================================================
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable

from src.banner import cprint


@dataclass
class RunConfig:
    """Per-run logging, preview, cancellation and delete options."""

    on_log: Callable[..., None] = cprint
    on_frame: Callable[[Any, list[dict], str], None] | None = None
    cancel_event: threading.Event | None = None
    delete_mode: bool | None = None
    crop_quality: int = 90

    def log(self, text, color="", bold=False):
        """Emit one progress line through the configured logger."""
        self.on_log(text, color=color, bold=bold)

    def emit_frame(self, pil_image, detections, label):
        """Offer a rendered frame to the optional live-preview callback."""
        if self.on_frame is not None:
            self.on_frame(pil_image, detections, label)

    def cancelled(self):
        """True once the owner has requested a cooperative stop."""
        return self.cancel_event is not None and self.cancel_event.is_set()
