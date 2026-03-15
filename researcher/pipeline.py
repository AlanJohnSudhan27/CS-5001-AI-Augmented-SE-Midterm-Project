"""5-phase research pipeline orchestrator."""

from __future__ import annotations

import time
from pathlib import Path

from agentlite import create_provider

from .agents import create_analyzer, create_critic, create_planner, create_writer
from .image import (
    IMAGE_CAPTION,
    IMAGE_FILENAME,
    IMAGE_REF,
    generate_topic_image,
)
from .ui import phase_complete, phase_header, status, success, warning


def run_research(
    query: str,
    planner_provider_name: str = "gemini",
    critic_provider_name: str = "groq",
    writer_provider_name: str = "groq",
    planner_model: str | None = None,
    critic_model: str | None = None,
    writer_model: str | None = None,
    output_file: str | None = None,
    no_image: bool = False,
) -> str:
    """Run the 5-phase research pipeline.

    Phases: Plan+Search -> Extract+Analyze -> Write -> Critique+Improve -> Finalize

    Args:
        query: The research topic to investigate.
        planner_provider_name: Provider for planning (Phase 1).
        critic_provider_name: Provider for critique (Phase 4).
        writer_provider_name: Provider for analysis and writing (Phases 2, 3).
        planner_model: Override model for the planner.
        critic_model: Override model for the critic.
        writer_model: Override model for the analyzer/writer.
        output_file: Optional file path to save findings.
        no_image: Skip image generation if True.
    """
    pipeline_start = time.time()

    # -- Set up providers --
    planner_provider = create_provider(planner_provider_name, model=planner_model)
    critic_provider = create_provider(critic_provider_name, model=critic_model)
    writer_provider = create_provider(writer_provider_name, model=writer_model)

    planner_display = f"{planner_provider_name}/{planner_model or getattr(planner_provider, 'model', '?')}"
    critic_display = f"{critic_provider_name}/{critic_model or getattr(critic_provider, 'model', '?')}"
    writer_display = f"{writer_provider_name}/{writer_model or getattr(writer_provider, 'model', '?')}"

    # ── PHASE 1/5: Plan + Search ──
    phase_header(1, 5, "Plan + Search", planner_display)

    t0 = time.time()
    planner = create_planner(planner_provider)
    research_findings = planner.run(
        f"Find and analyze academic papers about: {query}"
    )
    phase_complete(f"Found papers ({len(research_findings):,} chars)", time.time() - t0)

    # ── PHASE 2/5: Extract + Analyze ──
    phase_header(2, 5, "Extract + Analyze", writer_display)

    t0 = time.time()
    analyzer = create_analyzer(writer_provider)
    analysis = analyzer.run(
        f'Analyze these research findings about "{query}":\n\n{research_findings}'
    )
    phase_complete(f"Analysis complete ({len(analysis):,} chars)", time.time() - t0)

    # ── PHASE 3/5: Write Draft ──
    phase_header(3, 5, "Write Draft", writer_display)

    t0 = time.time()
    writer = create_writer(writer_provider)
    draft_report = writer.run(
        f'Write a polished markdown research report about "{query}" '
        f"based on this analysis:\n\n{analysis}"
    )
    phase_complete(f"Draft complete ({len(draft_report):,} chars)", time.time() - t0)

    # ── PHASE 4/5: Critique + Improve ──
    phase_header(4, 5, "Critique + Improve", critic_display)

    t0 = time.time()
    critic = create_critic(critic_provider)
    revised_report = critic.run(
        f'Review and improve this research report about "{query}". '
        f"Fix any issues and output the complete revised report:\n\n"
        f"{draft_report}"
    )
    phase_complete(f"Revision complete ({len(revised_report):,} chars)", time.time() - t0)

    # ── PHASE 5/5: Image + Finalize ──
    phase_header(5, 5, "Image + Finalize", "Gemini")

    t0 = time.time()
    result_path = None
    if not no_image:
        image_dir = str(Path(output_file).parent) if output_file else "."
        image_path = str(Path(image_dir) / IMAGE_FILENAME)
        result_path = generate_topic_image(query, output_path=image_path)
        if result_path:
            status(f"Generated image: {result_path}")
        else:
            warning("Image generation skipped or failed")
    else:
        status("Image generation skipped (--no-image)")

    # Build the full image block (image + caption)
    image_block = f"{IMAGE_REF}\n\n{IMAGE_CAPTION}"

    # Ensure image reference matches actual state
    if result_path:
        if IMAGE_REF not in revised_report:
            overview_pos = revised_report.find("## Overview")
            if overview_pos != -1:
                next_section = revised_report.find("\n## ", overview_pos + 1)
                if next_section == -1:
                    next_section = len(revised_report)
                revised_report = (
                    revised_report[:next_section]
                    + f"\n\n{image_block}\n"
                    + revised_report[next_section:]
                )
        elif IMAGE_CAPTION not in revised_report:
            revised_report = revised_report.replace(
                IMAGE_REF, image_block
            )
    else:
        revised_report = revised_report.replace(IMAGE_REF, "")
        revised_report = revised_report.replace(IMAGE_CAPTION, "")

    # Save report to file
    if output_file:
        Path(output_file).write_text(revised_report, encoding="utf-8")
        success(f"Saved report to {Path(output_file).resolve()}")

    phase_complete("Finalized", time.time() - t0)

    total_time = time.time() - pipeline_start
    success(f"Pipeline complete in {total_time:.1f}s")

    return revised_report
