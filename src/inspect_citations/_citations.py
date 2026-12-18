"""Parsing cited source ids from a completion."""

import re
from typing import Callable, Sequence

CitationParser = Callable[[str], list[str]]
"""Takes the agent's final completion and returns the source ids it cites."""

_STRIP = " \t\r.;)`*"


def _prefix_pattern(prefix: str) -> str:
    """Match a literal label with optional Markdown emphasis around it or its name."""
    variants = [prefix]
    for marker in ("*", "**", "_", "__"):
        variants.append(f"{marker}{prefix}{marker}")
        if prefix.endswith(":"):
            variants.append(f"{marker}{prefix[:-1]}{marker}:")
    return "(?:" + "|".join(map(re.escape, variants)) + ")"


def line_citations(
    prefix: str = "PAGE:", separator: str | Sequence[str] = (",", ";")
) -> CitationParser:
    """Cite sources on a labeled line, e.g. `PAGE: manual_00012, manual_00013`.

    Only the last line starting with `prefix` is used, so earlier drafts in the
    completion don't count. Ids are split on the separator(s) only, not on
    spaces, because real source ids can contain spaces.

    Args:
        prefix: Line label that introduces the citations.
        separator: Separator between cited ids, or several accepted
            separators. The default accepts both `,` and `;`, since agents
            use either.
    """
    separators = [separator] if isinstance(separator, str) else list(separator)
    split_re = re.compile("|".join(map(re.escape, separators)))
    line_re = re.compile(rf"^[ \t]*{_prefix_pattern(prefix)}[ \t]*(.*)$", re.MULTILINE)

    def parse(completion: str) -> list[str]:
        lines = line_re.findall(completion)
        if not lines:
            return []
        ids = (part.strip(_STRIP) for part in split_re.split(lines[-1]))
        return [i for i in ids if i]

    return parse
