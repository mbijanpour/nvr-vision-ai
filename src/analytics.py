"""
================================================================================
Per-run analytics accumulator.
================================================================================

The Stats class collects counters and timings for YOLO, Qwen, and both
face and hair recognition across the whole run. The module exposes a
single shared `stats` instance that any module can import and update:

    from src.analytics import stats
    stats.yolo_frames += 1

At the end of a run, call stats.report() to print a formatted summary.
The Qwen and face/hair sections only appear if those subsystems were used,
so a mode-4 run (face + hair only) does not show empty Qwen blocks and
vice versa.
================================================================================
"""

from src.banner import C, cprint, section_header


class Stats:
    """Accumulates counts and timings across the whole run."""

    def __init__(self):
        self.yolo_frames = 0              # how many frames YOLO analyzed
        self.yolo_time = 0.0              # cumulative YOLO seconds
        self.qwen_frames = 0              # how many frames Qwen analyzed
        self.qwen_time = 0.0              # cumulative Qwen seconds
        self.qwen_prompt_tokens = 0       # cumulative prompt tokens
        self.qwen_completion_tokens = 0   # cumulative completion tokens
        self.qwen_total_tokens = 0        # cumulative total tokens
        self.faces_detected = 0           # total faces found by SCRFD
        self.matches_found = 0            # videos flagged by FACE match
        self.hair_matches_found = 0       # videos flagged by HAIR match only
        self.videos_processed = 0         # videos run through the pipeline
        self.frames_extracted = 0         # total frames pulled from all videos

    def report(self):
        """Print a formatted analytics block to the terminal."""
        section_header("PERFORMANCE ANALYTICS")

        cprint(f"Videos processed        : {self.videos_processed}", C.WHITE)
        cprint(f"Total frames extracted  : {self.frames_extracted}", C.WHITE)

        # YOLO block (fast model) — always shown, every mode uses it.
        cprint("\n--- YOLO ---", C.BRIGHT_BLUE, bold=True)
        cprint(f"Frames analyzed         : {self.yolo_frames}", C.BLUE)
        cprint(f"Total time              : {self.yolo_time:.2f}s", C.BLUE)
        if self.yolo_frames > 0:
            avg_ms = (self.yolo_time / self.yolo_frames) * 1000
            cprint(f"Average per frame       : {avg_ms:.1f} ms", C.BLUE)

        # Recognition block — only shown if faces or hair were involved.
        if (self.faces_detected > 0 or self.matches_found > 0
                or self.hair_matches_found > 0):
            cprint("\n--- Recognition ---", C.BRIGHT_CYAN, bold=True)
            cprint(f"Faces detected          : {self.faces_detected}", C.CYAN)
            cprint(f"Face-matched videos     : {self.matches_found}", C.CYAN)
            cprint(f"Hair-matched videos     : {self.hair_matches_found}", C.CYAN)

        # Qwen block — only shown if Qwen was used.
        if self.qwen_frames > 0:
            cprint("\n--- Qwen (VLM) ---", C.BRIGHT_MAGENTA, bold=True)
            cprint(f"Frames analyzed         : {self.qwen_frames}", C.MAGENTA)
            cprint(f"Total time              : {self.qwen_time:.2f}s", C.MAGENTA)
            avg_s = self.qwen_time / self.qwen_frames
            cprint(f"Average per frame       : {avg_s:.2f} s", C.MAGENTA)

            cprint("\n--- Token usage ---", C.BRIGHT_MAGENTA, bold=True)
            cprint(f"Prompt tokens           : {self.qwen_prompt_tokens}",
                   C.MAGENTA)
            cprint(f"Completion tokens       : {self.qwen_completion_tokens}",
                   C.MAGENTA)
            cprint(f"Total tokens            : {self.qwen_total_tokens}",
                   C.BRIGHT_MAGENTA, bold=True)
            if self.qwen_total_tokens > 0:
                avg_prompt = self.qwen_prompt_tokens / self.qwen_frames
                avg_completion = self.qwen_completion_tokens / self.qwen_frames
                cprint(f"Avg per call            : {avg_prompt:.0f} prompt + "
                       f"{avg_completion:.1f} completion", C.MAGENTA)

        # Combined inference time
        total_time = self.yolo_time + self.qwen_time
        cprint(f"\nTotal inference time    : {total_time:.2f}s",
               C.BRIGHT_WHITE, bold=True)

        # Speed ratio justifies the two-stage design.
        if self.yolo_frames > 0 and self.qwen_frames > 0:
            yolo_avg_ms = (self.yolo_time / self.yolo_frames) * 1000
            qwen_avg_ms = (self.qwen_time / self.qwen_frames) * 1000
            ratio = qwen_avg_ms / yolo_avg_ms if yolo_avg_ms > 0 else 0
            cprint(f"Qwen is ~{ratio:.0f}x slower per frame than YOLO",
                   C.BRIGHT_YELLOW, bold=True)

    def reset(self):
        """Zero all counters. Called at the start of each run in menu mode."""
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
        self.videos_processed = 0
        self.frames_extracted = 0


# Module-level singleton imported by every other module.
stats = Stats()