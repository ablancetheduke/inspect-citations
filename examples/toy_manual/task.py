"""Runnable offline Inspect AI example for inspect-citations.

Evaluates a retrieval agent over an invented 12-page product manual
(the Aurora K2 Electric Kettle). Three facts deliberately appear on two
different pages so ``citation_match`` and ``cited_support`` can disagree
when an agent cites the alternative supporting page.

Run offline with mockllm::

    inspect eval examples/toy_manual/task.py --model mockllm/model
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import generate, system_message, use_tools
from inspect_ai.tool import ToolError, tool

from inspect_citations import (
    citation_match,
    cited_read,
    cited_support,
    from_mapping,
)

HERE = Path(__file__).resolve().parent
TOKEN = re.compile(r"[a-z0-9]+")


def _load_pages() -> dict[str, str]:
    raw = json.loads((HERE / "pages.json").read_text(encoding="utf-8"))
    return {page["id"]: page["text"] for page in raw}


PAGES: dict[str, str] = _load_pages()


def _tokens(text: str) -> set[str]:
    return set(TOKEN.findall(text.lower()))


@tool
def search_pages():
    """Keyword search over the Aurora K2 manual pages."""

    async def execute(query: str, top_k: int = 4) -> str:
        """Search manual pages by keyword overlap.

        Args:
            query: Keywords describing what to look up.
            top_k: Maximum number of matching pages to return (1-10).
        """
        q_terms = _tokens(query)
        scored: list[tuple[int, str]] = []
        for pid, text in PAGES.items():
            overlap = len(q_terms & _tokens(text))
            if overlap > 0:
                scored.append((overlap, pid))
        scored.sort(key=lambda item: (-item[0], item[1]))
        limit = max(1, min(int(top_k), 10))
        hits = scored[:limit]
        if not hits:
            return "No matching pages."
        return "\n".join(
            f"{pid} (matches={count}): {PAGES[pid].splitlines()[0]}"
            for count, pid in hits
        )

    return execute


@tool
def read_page():
    """Read the full text of a single Aurora K2 manual page."""

    async def execute(page_id: str) -> str:
        """Return the full text of a manual page by ID.

        Args:
            page_id: Page ID returned by search_pages (e.g. aurora_k2_02).
        """
        pid = page_id.strip()
        text = PAGES.get(pid)
        if text is None:
            raise ToolError(f"Unknown page id: {page_id}")
        return f"Page: {pid}\n\n{text}"

    return execute


def _dataset() -> MemoryDataset:
    raw = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    samples = [
        Sample(
            id=q["id"],
            input=q["question"],
            target=q["answer"],
            metadata={
                "gold_id": q["gold_id"],
                "alt_ids": q["alt_ids"],
            },
        )
        for q in raw
    ]
    return MemoryDataset(samples, name="aurora_k2_toy_manual")


SYSTEM_PROMPT = """You answer questions about the Aurora K2 Electric Kettle manual.
Use search_pages to find relevant pages and read_page to read them before answering.
Answer only from pages you read.

End with exactly two lines:
ANSWER: <short answer>
PAGE: <page id>"""


@task
def toy_manual() -> Task:
    """Aurora K2 toy manual QA task demonstrating all inspect-citations scorers."""
    return Task(
        dataset=_dataset(),
        solver=[
            system_message(SYSTEM_PROMPT),
            use_tools(search_pages(), read_page()),
            generate(),
        ],
        scorer=[
            citation_match(target="metadata:gold_id"),
            cited_read(),
            cited_support(from_mapping(PAGES)),
        ],
        message_limit=20,
    )
