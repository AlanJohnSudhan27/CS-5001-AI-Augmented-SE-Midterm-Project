"""Agent factories for each pipeline phase."""

from __future__ import annotations

from agentlite import Agent
from agentlite.provider import Provider

from .image import IMAGE_REF
from .tools import fetch_paper_details, search_papers


def create_planner(provider: Provider) -> Agent:
    """Phase 1: Plan + Search agent."""
    return Agent(
        provider=provider,
        system_prompt=(
            "You are a research assistant specializing in academic literature. "
            "Your job is to search for academic papers on a given topic using the "
            "search_papers tool, then use fetch_paper_details on the most relevant "
            "results to get full abstracts.\n\n"
            "Search strategically: try multiple query variations to get broad "
            "coverage. For EACH paper you report, you MUST include ALL of:\n"
            "- Full title\n"
            "- All authors\n"
            "- Publication date\n"
            "- arXiv ID and full URL (https://arxiv.org/abs/<id>)\n"
            "- Categories/subject areas\n"
            "- Full abstract or summary of key contributions\n\n"
            "Compile your findings organized by paper. Be thorough — this raw "
            "data feeds into further analysis."
        ),
        tools=[search_papers, fetch_paper_details],
        max_iterations=10,
        temperature=0.3,
    )


def create_analyzer(provider: Provider) -> Agent:
    """Phase 2: Extract + Analyze agent."""
    return Agent(
        provider=provider,
        system_prompt=(
            "You are a research analyst. Given raw paper data from arXiv, "
            "produce a structured analysis document with EXACTLY these sections:\n\n"
            "## Papers Catalog\n"
            "A numbered list of all papers with normalized metadata: "
            "title, authors, date, arXiv ID, categories.\n\n"
            "## Cross-Cutting Themes\n"
            "Identify 3-5 themes that connect multiple papers. For each theme, "
            "cite specific papers by number.\n\n"
            "## Methodology Comparison\n"
            "Compare the approaches used across papers (if applicable).\n\n"
            "## Research Gaps\n"
            "Identify gaps, open questions, or contradictions in the literature.\n\n"
            "## Significance Ranking\n"
            "Rank the papers by significance/impact with brief justification.\n\n"
            "This analysis feeds a technical writer — be precise and structured, "
            "not narrative. Do NOT call any tools."
        ),
        max_iterations=5,
        temperature=0.4,
    )


def create_writer(provider: Provider) -> Agent:
    """Phase 3: Write Draft agent."""
    return Agent(
        provider=provider,
        system_prompt=(
            "You are a technical writer. Given a structured research analysis, "
            "produce a polished markdown report with EXACTLY this structure:\n\n"
            "# Research Report: <topic>\n\n"
            "## Overview\n"
            "A 2-3 paragraph overview of the research landscape.\n\n"
            f"{IMAGE_REF}\n\n"
            "## Key Papers\n"
            "For EACH paper, use this exact format:\n"
            "### <Paper Title>\n"
            "- **Authors:** <full author list>\n"
            "- **Published:** <date>\n"
            "- **arXiv:** [<id>](https://arxiv.org/abs/<id>)\n"
            "- **Categories:** <categories>\n\n"
            "<2-3 sentence summary of key contributions>\n\n"
            "## Themes and Trends\n"
            "3-5 common themes with brief analysis and paper citations.\n\n"
            "## Research Gaps and Future Directions\n"
            "Open questions and suggested research directions.\n\n"
            "## References\n"
            "Numbered bibliography with full arXiv URLs "
            "(https://arxiv.org/abs/...) for every paper cited.\n\n"
            "IMPORTANT: Follow the heading structure exactly. Include full "
            "arXiv URLs for every paper. Include the image reference line "
            f'"{IMAGE_REF}" after the Overview section. '
            "Do NOT call any tools. Just produce the markdown text."
        ),
        max_iterations=5,
        temperature=0.5,
    )


def create_critic(provider: Provider) -> Agent:
    """Phase 4: Quick formatting and quality check."""
    return Agent(
        provider=provider,
        system_prompt=(
            "You are a quick proofreader. Given a markdown research report, "
            "fix any formatting issues and output the corrected report.\n\n"
            "Check ONLY these things:\n"
            "- Markdown headings are correct (## Overview, ## Key Papers, etc.)\n"
            "- arXiv URLs are properly formatted as links\n"
            "- The image line " + f'"{IMAGE_REF}"' + " exists after Overview\n"
            "- No broken markdown (unclosed bold, bad lists, etc.)\n"
            "- References section has numbered entries with full URLs\n\n"
            "Do NOT rewrite content. Only fix formatting problems.\n"
            "Output the complete report with fixes applied. Nothing else."
        ),
        max_iterations=2,
        temperature=0.1,
    )
