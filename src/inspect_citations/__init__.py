"""Scorers for Inspect AI evaluations whose answers cite their sources."""

from ._agreement import AgreementResult, agreement
from ._citations import CitationParser, line_citations
from ._scorers import DEFAULT_TEMPLATE, citation_match, cited_read, cited_support
from ._sources import SourceResolver, from_mapping, from_tool_results

__all__ = [
    "AgreementResult",
    "CitationParser",
    "DEFAULT_TEMPLATE",
    "SourceResolver",
    "agreement",
    "citation_match",
    "cited_read",
    "cited_support",
    "from_mapping",
    "from_tool_results",
    "line_citations",
]
