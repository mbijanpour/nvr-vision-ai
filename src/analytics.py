"""
================================================================================
Per-run analytics accumulator.
================================================================================

The Stats class collects counters and timings for YOLO, Qwen, ArcFace, and
Face YOLO across the whole run. The module exposes a single shared `stats`
instance that any module can import and update:

    from src.analytics import stats
    stats.yolo_frames += 1

At the end of a run, call stats.report() to print a formatted summary.
Qwen, ArcFace, and Recognition sections only appear if those subsystems
were used, so a mode-4 run (face only) does not show empty Qwen blocks.
================================================================================
"""

from src.banner import C, cprint


class Stats:
    """Accumulates counts and timings across the whole run."""

    def __init__(self):
        # YOLO (person detection)
        self.yolo_frames = 0
        self.yolo_time = 0.0

        # Qwen VLM (gender / person confirmation)
        self.qwen_frames = 0
        self.qwen_time = 0.0
        self.qwen_prompt_tokens = 0
        self.qwen_completion_tokens = 0
        self.qwen_total_tokens = 0

        # Recognition (Mode 5 / Mode F)
        self.faces_detected = 0
        self.matches_found = 0
        self.hair_matches_found = 0

        # ArcFace (embedding + alignment)
        self.arc_frames = 0
        self.arc_time = 0.0

        # Face YOLO (YOLOv8-Face detection)
        self.face_yolo_frames = 0
        self.face_yolo_time = 0.0

        # Cache diagnostics
        self.face_cache_hits = 0
        self.face_cache_misses = 0
        self.face_cache_size = 0
        self.face_zero_detections = 0

        # Batch totals
        self.videos_processed = 0
        self.frames_extracted = 0

    def report(self, log=cprint):
        """Emit a formatted analytics block through the given logger."""
        log("=" * 70, C.BRIGHT_CYAN)
        log("PERFORMANCE ANALYTICS", C.BRIGHT_CYAN, bold=True)
        log("=" * 70, C.BRIGHT_CYAN)

        log(f"Videos processed        : {self.videos_processed}", C.WHITE)
        log(f"Total frames extracted  : {self.frames_extracted}", C.WHITE)

        # --- YOLO (person) ---
        log("\n--- YOLO (Person) ---", C.BRIGHT_BLUE, bold=True)
        log(f"Frames analyzed         : {self.yolo_frames}", C.BLUE)
        log(f"Total time              : {self.yolo_time:.2f}s", C.BLUE)
        if self.yolo_frames > 0:
            avg_ms = (self.yolo_time / self.yolo_frames) * 1000
            log(f"Average per frame       : {avg_ms:.1f} ms", C.BLUE)

        # --- Face YOLO ---
        if self.face_yolo_frames > 0:
            log("\n--- YOLOv8-Face ---", C.BRIGHT_CYAN, bold=True)
            log(f"Crops analyzed          : {self.face_yolo_frames}", C.CYAN)
            log(f"Total time              : {self.face_yolo_time:.2f}s", C.CYAN)
            avg_ms = (self.face_yolo_time / self.face_yolo_frames) * 1000
            log(f"Average per crop        : {avg_ms:.1f} ms", C.CYAN)

        # --- ArcFace ---
        if self.arc_frames > 0:
            log("\n--- ArcFace (Embedding) ---", C.BRIGHT_MAGENTA, bold=True)
            log(f"Crops embedded          : {self.arc_frames}", C.MAGENTA)
            log(f"Total time              : {self.arc_time:.2f}s", C.MAGENTA)
            avg_ms = (self.arc_time / self.arc_frames) * 1000
            log(f"Average per crop        : {avg_ms:.1f} ms", C.MAGENTA)

        # --- Recognition summary ---
        if (self.faces_detected > 0 or self.matches_found > 0
                or self.hair_matches_found > 0):
            log("\n--- Recognition ---", C.BRIGHT_CYAN, bold=True)
            log(f"Faces detected          : {self.faces_detected}", C.CYAN)
            log(f"Face-matched videos     : {self.matches_found}", C.CYAN)
            log(f"Hair-matched videos     : {self.hair_matches_found}", C.CYAN)
            total_lookups = self.face_cache_hits + self.face_cache_misses
            if total_lookups > 0:
                hit_rate = (self.face_cache_hits / total_lookups) * 100
                log(f"Cache hits / misses     : {self.face_cache_hits} / "
                    f"{self.face_cache_misses} ({hit_rate:.1f}% hit)",
                    C.CYAN)
            log(f"Cache entries           : {self.face_cache_size}", C.CYAN)
            log(f"Zero-face detections    : {self.face_zero_detections}", C.CYAN)

        # --- Qwen ---
        if self.qwen_frames > 0:
            log("\n--- Qwen (VLM) ---", C.BRIGHT_MAGENTA, bold=True)
            log(f"Frames analyzed         : {self.qwen_frames}", C.MAGENTA)
            log(f"Total time              : {self.qwen_time:.2f}s", C.MAGENTA)
            avg_s = self.qwen_time / self.qwen_frames
            log(f"Average per frame       : {avg_s:.2f} s", C.MAGENTA)

            log("\n--- Token usage ---", C.BRIGHT_MAGENTA, bold=True)
            log(f"Prompt tokens           : {self.qwen_prompt_tokens}",
                C.MAGENTA)
            log(f"Completion tokens       : {self.qwen_completion_tokens}",
                C.MAGENTA)
            log(f"Total tokens            : {self.qwen_total_tokens}",
                C.BRIGHT_MAGENTA, bold=True)
            if self.qwen_total_tokens > 0:
                avg_prompt = self.qwen_prompt_tokens / self.qwen_frames
                avg_completion = self.qwen_completion_tokens / self.qwen_frames
                log(f"Avg per call            : {avg_prompt:.0f} prompt + "
                    f"{avg_completion:.1f} completion", C.MAGENTA)

        # --- Combined inference time ---
        total_time = self.yolo_time + self.qwen_time + self.arc_time + self.face_yolo_time
        log(f"\nTotal inference time    : {total_time:.2f}s",
            C.BRIGHT_WHITE, bold=True)

        # --- Speed ratio (YOLO vs Qwen) ---
        if self.yolo_frames > 0 and self.qwen_frames > 0:
            yolo_avg_ms = (self.yolo_time / self.yolo_frames) * 1000
            qwen_avg_ms = (self.qwen_time / self.qwen_frames) * 1000
            ratio = qwen_avg_ms / yolo_avg_ms if yolo_avg_ms > 0 else 0
            log(f"Qwen is ~{ratio:.0f}x slower per frame than YOLO",
                C.BRIGHT_YELLOW, bold=True)

    def reset(self):
        """Zero all counters. Called at the start of each run."""
        self.yolo_frames = 0
        self.yolo_time = 0.0
        self.qwen_frames = 0
        self.qwen_time = 0.0
        self.qwen_prompt_tokens = 0
        self.qwen_completion_tokens = 0
        self.qwen_total_tokens = 0
        self.faces_detected = 0
        self.matches_found = 0
        self.hair_matches_found = 0
        self.arc_frames = 0
        self.arc_time = 0.0
        self.face_yolo_frames = 0
        self.face_yolo_time = 0.0
        self.face_cache_hits = 0
        self.face_cache_misses = 0
        self.face_cache_size = 0
        self.face_zero_detections = 0
        self.videos_processed = 0
        self.frames_extracted = 0


# Module-level singleton imported by every other module.
stats = Stats()