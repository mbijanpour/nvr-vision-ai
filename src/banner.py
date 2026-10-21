"""
================================================================================
Terminal banner, colors, and shared print helpers.
================================================================================

Provides:
  - C               : a namespace of ANSI escape codes
  - cprint()        : print with optional color + bold
  - section_header(): print a "=====" banner around a title
  - print_banner()  : print the Umbrella Security Solutions ASCII art

Everything else in the project imports from here for consistent output.
================================================================================
"""

import os
import sys


# Enable ANSI escape sequence processing on Windows consoles.
# On Windows 10/11 this is usually on by default in Windows Terminal and
# PowerShell 7, but on legacy consoles it must be explicitly enabled.
# Harmless on non-Windows platforms.
if os.name == "nt":
    os.system("")


# =============================================================================
# ANSI COLOR CODES
# =============================================================================

class C:
    """ANSI escape codes for terminal coloring."""
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"

    RED     = "\033[31m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    BLUE    = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN    = "\033[36m"
    WHITE   = "\033[37m"

    BRIGHT_RED     = "\033[91m"
    BRIGHT_GREEN   = "\033[92m"
    BRIGHT_YELLOW  = "\033[93m"
    BRIGHT_BLUE    = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"
    BRIGHT_CYAN    = "\033[96m"
    BRIGHT_WHITE   = "\033[97m"

    # 256-color orange, used for video names.
    ORANGE = "\033[38;5;208m"


# =============================================================================
# PRINT HELPERS
# =============================================================================

def cprint(text, color="", bold=False):
    """
    Print text with optional color and bold styling.

    Args:
        text (str): The text to print.
        color (str): An ANSI color code from the C class. Empty = default.
        bold (bool): If True, prefix the text with the bold escape code.
    """
    prefix = (C.BOLD if bold else "") + color
    print(f"{prefix}{text}{C.RESET}")

     # Also write to the log file, if logging is active.
    # Import here, not at module level, to avoid a startup-time import cycle.
    from src import logging_setup
    logging_setup.log_line(text)


def section_header(title):
    """
    Print a full-width section banner for readability in the log.

    Example output:
        ======================================================================
        RESULTS SUMMARY
        ======================================================================
    """
    bar = "=" * 70
    cprint(bar, C.BRIGHT_CYAN)
    cprint(title, C.BRIGHT_CYAN, bold=True)
    cprint(bar, C.BRIGHT_CYAN)


def print_banner():
    """
    Display the Umbrella Security Solutions banner at startup.

    Composed of:
      - A full-width bright cyan top border (70 '=' characters)
      - "UMBRELLA" rendered in block letters (bright white, bold)
      - "SECURITY SOLUTIONS" as a spaced subtitle (bright red, bold)
      - A full-width bright cyan bottom border

    Left-aligned with no leading indentation so the borders line up
    exactly with the section_header() bars used elsewhere.
    """
    # All 8 letters of UMBRELLA, including the two L's and the final A.
    # Lines 4 and 5 end with a literal backslash; those use regular strings
    # with doubled backslashes because raw strings cannot end with "\".
    umbrella_text = [
        r" _    _ __  __ ____  ____  _____ _      _        _   ",
        r"| |  | |  \/  | __ )|  _ \| ____| |    | |      / \  ",
        r"| |  | | |\/| |  _ \| |_) |  _| | |    | |     / _ \ ",
        "| |__| | |  | | |_) |  _ <| |___| |___ | |___ / ___ \\",
        " \\____/|_|  |_|____/|_| \\_\\_____|_____|_____|/_/   \\_\\",
    ]

    subtitle = "S E C U R I T Y   S O L U T I O N S"
    bar = "=" * 70

    print()
    cprint(bar, C.BRIGHT_CYAN)

    for line in umbrella_text:
        cprint(line, C.BRIGHT_WHITE, bold=True)

    print()
    cprint(subtitle, C.BRIGHT_RED, bold=True)

    cprint(bar, C.BRIGHT_CYAN)
    print()