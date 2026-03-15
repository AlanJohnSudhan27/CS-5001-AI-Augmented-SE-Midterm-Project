"""CLI entry point for the researcher pipeline."""

from __future__ import annotations

import argparse
import logging
import sys

from dotenv import load_dotenv

from .pipeline import run_research
from .ui import banner, error, final_header

PROVIDER_CHOICES = ["gemini", "groq", "openai", "ollama"]


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Literature Researcher — multi-provider agentlite demo",
    )
    parser.add_argument("query", help="Research topic to search for")
    parser.add_argument("--output", "-o", help="Save findings to this file")
    parser.add_argument(
        "--planner",
        default="gemini",
        choices=PROVIDER_CHOICES,
        help="Provider for planning phase (default: gemini)",
    )
    parser.add_argument(
        "--critic",
        default="groq",
        choices=PROVIDER_CHOICES,
        help="Provider for critique phase (default: groq)",
    )
    parser.add_argument(
        "--writer",
        default="groq",
        choices=PROVIDER_CHOICES,
        help="Provider for writing phase (default: groq)",
    )
    # Backward compat: --summarizer is an alias for --writer
    parser.add_argument(
        "--summarizer",
        dest="writer",
        choices=PROVIDER_CHOICES,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--planner-model", help="Override model for the planner")
    parser.add_argument("--critic-model", help="Override model for the critic")
    parser.add_argument("--writer-model", help="Override model for the writer")
    # Backward compat alias
    parser.add_argument(
        "--summarizer-model", dest="writer_model", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--no-image", action="store_true", help="Skip topic image generation"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging"
    )
    args = parser.parse_args()

    # Only show warnings+ by default; INFO with --verbose.
    # Never show DEBUG (httpx/httpcore noise) unless RESEARCHER_DEBUG is set.
    import os

    if os.environ.get("RESEARCHER_DEBUG"):
        log_level = logging.DEBUG
    elif args.verbose:
        log_level = logging.INFO
    else:
        log_level = logging.WARNING

    logging.basicConfig(level=log_level, format="%(levelname)s: %(message)s")
    # Silence noisy HTTP libraries even in verbose mode
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    banner(args.query, args.planner, args.critic, args.writer)

    try:
        report = run_research(
            query=args.query,
            planner_provider_name=args.planner,
            critic_provider_name=args.critic,
            writer_provider_name=args.writer,
            planner_model=args.planner_model,
            critic_model=args.critic_model,
            writer_model=args.writer_model,
            output_file=args.output,
            no_image=args.no_image,
        )
        final_header()
        print(report)
    except KeyboardInterrupt:
        print("\n\nResearch interrupted.")
        sys.exit(1)
    except Exception as e:
        error(f"Research failed: {e}")
        sys.exit(1)
