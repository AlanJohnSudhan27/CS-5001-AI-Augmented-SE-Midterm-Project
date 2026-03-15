"""Colored terminal output for the research pipeline."""

from __future__ import annotations

import sys

# ANSI color codes — disabled if output is not a terminal
_USE_COLOR = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

RESET = "\033[0m" if _USE_COLOR else ""
BOLD = "\033[1m" if _USE_COLOR else ""
DIM = "\033[2m" if _USE_COLOR else ""
CYAN = "\033[36m" if _USE_COLOR else ""
GREEN = "\033[32m" if _USE_COLOR else ""
YELLOW = "\033[33m" if _USE_COLOR else ""
RED = "\033[31m" if _USE_COLOR else ""
MAGENTA = "\033[35m" if _USE_COLOR else ""
BLUE = "\033[34m" if _USE_COLOR else ""


def phase_header(phase: int, total: int, name: str, provider: str) -> None:
    """Print a colored phase header."""
    bar = f"{CYAN}{BOLD}{'━' * 60}{RESET}"
    label = f"{CYAN}{BOLD}  Phase {phase}/{total}: {name}{RESET}"
    prov = f"{DIM}  Provider: {provider}{RESET}"
    print(f"\n{bar}\n{label}\n{prov}\n{bar}")


def phase_complete(message: str, elapsed: float) -> None:
    """Print phase completion with timing."""
    print(f"  {GREEN}✓{RESET} {message} {DIM}({elapsed:.1f}s){RESET}")


def status(message: str) -> None:
    """Print a status message."""
    print(f"  {BLUE}→{RESET} {message}")


def success(message: str) -> None:
    """Print a success message."""
    print(f"  {GREEN}✓{RESET} {BOLD}{message}{RESET}")


def warning(message: str) -> None:
    """Print a warning message."""
    print(f"  {YELLOW}⚠{RESET} {message}")


def error(message: str) -> None:
    """Print an error message."""
    print(f"  {RED}✗{RESET} {message}")


def banner(topic: str, planner: str, critic: str, writer: str) -> None:
    """Print the startup banner."""
    line = f"{MAGENTA}{BOLD}{'━' * 60}{RESET}"
    print(f"\n{line}")
    print(f"  {MAGENTA}{BOLD}Literature Researcher{RESET} {DIM}— agentlite 5-phase pipeline{RESET}")
    print(f"{line}")
    print(f"  {BOLD}Topic:{RESET}    {topic}")
    print(f"  {BOLD}Planner:{RESET}  {planner}")
    print(f"  {BOLD}Critic:{RESET}   {critic}")
    print(f"  {BOLD}Writer:{RESET}   {writer}")
    print()


def final_header() -> None:
    """Print the final report header."""
    line = f"{GREEN}{BOLD}{'━' * 60}{RESET}"
    print(f"\n{line}")
    print(f"  {GREEN}{BOLD}FINAL REPORT{RESET}")
    print(f"{line}\n")
