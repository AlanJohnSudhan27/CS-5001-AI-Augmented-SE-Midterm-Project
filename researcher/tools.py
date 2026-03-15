"""arXiv search tools for the research pipeline."""

from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET

import httpx

from agentlite import tool

logger = logging.getLogger(__name__)

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}


def _parse_arxiv_response(xml_text: str, truncate_summary: int = 0) -> list[dict]:
    """Parse arXiv Atom XML into a list of paper dicts.

    Args:
        xml_text: Raw XML response from arXiv API.
        truncate_summary: If > 0, truncate summary to this many characters.
    """
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        id_elem = entry.find("atom:id", ARXIV_NS)
        title_elem = entry.find("atom:title", ARXIV_NS)
        published_elem = entry.find("atom:published", ARXIV_NS)
        summary_elem = entry.find("atom:summary", ARXIV_NS)

        if id_elem is None or title_elem is None:
            continue

        raw_id = id_elem.text or ""
        summary_text = (summary_elem.text or "").strip() if summary_elem is not None else ""
        if truncate_summary > 0 and len(summary_text) > truncate_summary:
            summary_text = summary_text[:truncate_summary] + "..."

        paper: dict = {
            "id": raw_id.split("/abs/")[-1],
            "title": (title_elem.text or "").strip().replace("\n", " "),
            "authors": [
                a.find("atom:name", ARXIV_NS).text  # type: ignore[union-attr]
                for a in entry.findall("atom:author", ARXIV_NS)
                if a.find("atom:name", ARXIV_NS) is not None
            ],
            "published": (published_elem.text or "")[:10] if published_elem is not None else "",
            "summary": summary_text,
        }

        for link in entry.findall("atom:link", ARXIV_NS):
            if link.get("title") == "pdf":
                paper["pdf_url"] = link.get("href")

        categories = entry.findall("atom:category", ARXIV_NS)
        if categories:
            paper["categories"] = [
                c.get("term", "") for c in categories if c.get("term")
            ]

        papers.append(paper)
    return papers


@tool
def search_papers(query: str, max_results: int = 5) -> str:
    """Search for academic papers on arXiv matching a query.

    Args:
        query: Search terms for finding papers.
        max_results: Maximum number of results to return (1-20).
    """
    max_results = max(1, min(max_results, 20))
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    logger.info(f"Searching arXiv for: {query} (max {max_results} results)")
    resp = httpx.get(ARXIV_API_URL, params=params, timeout=30.0)
    resp.raise_for_status()
    papers = _parse_arxiv_response(resp.text, truncate_summary=500)
    logger.info(f"Found {len(papers)} papers")
    return json.dumps(papers, indent=2)


@tool
def fetch_paper_details(arxiv_id: str) -> str:
    """Fetch detailed information about a specific arXiv paper by its ID.

    Args:
        arxiv_id: The arXiv paper identifier (e.g. '2301.07041').
    """
    logger.info(f"Fetching details for paper: {arxiv_id}")
    params = {"id_list": arxiv_id}
    resp = httpx.get(ARXIV_API_URL, params=params, timeout=30.0)
    resp.raise_for_status()
    papers = _parse_arxiv_response(resp.text)
    if not papers:
        return json.dumps({"error": f"No paper found with ID {arxiv_id}"})
    return json.dumps(papers[0], indent=2)
