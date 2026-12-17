"""Scorers for answers that cite their sources."""

import re

from inspect_ai.model import Model, get_model
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState

from ._citations import CitationParser, _prefix_pattern, line_citations
from ._sources import SourceResolver, tool_texts

DEFAULT_TEMPLATE = """You check whether cited sources support an answer.

Question: {question}

Answer given: {answer}

Text of the source(s) the answer cites:
{sources}

Does the cited text contain the information needed for this answer to the
question? Judge only support by these sources, not whether you think the answer
is true. Partial support counts only if it covers the core of the answer. An
answer that says the information was not found, or doesn't answer the question,
is not supported.
Reply with a one-sentence reason, then a final line "GRADE: S" (supported) or
"GRADE: U" (not supported)."""

_GRADE = re.compile(_prefix_pattern("GRADE:") + r"\s*([SU])\b")
_TRAILING_INT = re.compile(r"^(.*?)(\d+)$")


@scorer(metrics=[accuracy(), stderr()])
def citation_match(
    parser: CitationParser = line_citations(),
    target: str = "metadata:gold_id",
    adjacency: int = 0,
) -> Scorer:
    """CORRECT if the agent cites the labeled gold source.

    This is the usual exact-id check. Compare it with `cited_support()` to see
    how many misses cite a different source that still supports the answer.

    Args:
        parser: Extracts cited ids from the completion.
        target: Where the gold id(s) come from: `"metadata:<key>"` for
            `state.metadata[key]` (a string or a list of strings), or
            `"target"` for the sample target.
        adjacency: Also accept ids that share a prefix with a gold id and whose
            trailing number is within this distance (e.g. `manual_00082` for
            gold `manual_00083` with `adjacency=1`), for answers that run
            across adjacent pages.
    """
    gold_spec = target

    async def score(state: TaskState, target: Target) -> Score:
        cited = parser(state.output.completion)
        gold = _gold_ids(state, target, gold_spec)
        matched = [c for c in cited if any(_near(c, g, adjacency) for g in gold)]
        return Score(
            value=CORRECT if matched else INCORRECT,
            answer=", ".join(cited),
            explanation=f"gold: {', '.join(gold)}",
            metadata={"cited": cited, "gold": gold},
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def cited_read(
    parser: CitationParser = line_citations(),
    tool: str | list[str] = "read_page",
    arg: str = "page_id",
) -> Scorer:
    """CORRECT if the agent opened every source it cites. No grader model.

    Catches citations of sources the agent never read, e.g. an id copied from a
    search snippet. Reads whose tool call returned an error don't count.

    Args:
        parser: Extracts cited ids from the completion.
        tool: Name(s) of the tool that opens a source.
        arg: Name of the tool argument that holds the source id.
    """
    tools = {tool} if isinstance(tool, str) else set(tool)

    async def score(state: TaskState, target: Target) -> Score:
        cited = parser(state.output.completion)
        read = tool_texts(state, tools, arg)
        unread = [c for c in cited if c not in read]
        if not cited:
            explanation = "no source cited"
        elif unread:
            explanation = f"cited but not read: {', '.join(unread)}"
        else:
            explanation = "all cited sources were read"
        return Score(
            value=CORRECT if cited and not unread else INCORRECT,
            answer=", ".join(cited),
            explanation=explanation,
            metadata={"cited": cited, "unread": unread},
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def cited_support(
    resolver: SourceResolver,
    parser: CitationParser = line_citations(),
    answer_prefix: str | None = "ANSWER:",
    model: str | Model | None = None,
    max_sources: int = 3,
    max_chars: int = 6000,
    template: str = DEFAULT_TEMPLATE,
) -> Scorer:
    """CORRECT if the text of the cited sources supports the agent's answer.

    A grader model reads the question, the answer and the text of each cited
    source. Any cited source can count, not only the labeled one. Answers that
    cite nothing resolvable are INCORRECT without a grader call. A grader reply
    without a `GRADE: S` or `GRADE: U` line is unscored, since it is a failure
    of the grader rather than of the agent.

    Args:
        resolver: Maps a cited id to its text, e.g. `from_mapping(corpus)` or
            `from_tool_results("read_page")`.
        parser: Extracts cited ids from the completion.
        answer_prefix: Line label of the final answer. The last such line is
            graded; if there is none (or `None`), the whole completion is.
        model: Grader model. Defaults to the model bound to the `grader` role,
            or the model being evaluated.
        max_sources: Grade at most this many resolvable sources in citation order.
        max_chars: Truncate each source to this many characters.
        template: Grader prompt with `{question}`, `{answer}` and `{sources}`.
    """

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion
        cited = parser(completion)
        resolved = {c: resolver(state, c) for c in cited}
        sources = {c: text for c, text in resolved.items() if text is not None}
        selected = list(sources)[:max_sources]
        unresolved = [c for c, text in resolved.items() if text is None]
        answer = _final_answer(completion, answer_prefix)
        metadata = {"cited": cited, "resolved": selected, "unresolved": unresolved}
        if not selected:
            return Score(
                value=INCORRECT,
                answer=answer,
                explanation="no resolvable source cited",
                metadata=metadata,
            )

        source_text = "\n\n".join(
            f"--- {source_id}\n{sources[source_id][:max_chars]}"
            for source_id in selected
        )
        grader = get_model(model, role="grader")
        result = await grader.generate(
            template.format(
                question=state.input_text, answer=answer, sources=source_text
            )
        )
        grades = _GRADE.findall(result.completion)
        if not grades:
            return Score.unscored(
                reason="grader reply had no GRADE line",
                answer=answer,
                explanation=result.completion,
                metadata=metadata,
            )
        return Score(
            value=CORRECT if grades[-1] == "S" else INCORRECT,
            answer=answer,
            explanation=result.completion,
            metadata=metadata,
        )

    return score


def _gold_ids(state: TaskState, target: Target, spec: str) -> list[str]:
    if spec == "target":
        return [t.strip() for t in target.target]
    if spec.startswith("metadata:"):
        key = spec.removeprefix("metadata:")
        if key not in state.metadata:
            raise ValueError(f"Sample metadata has no '{key}' key")
        value = state.metadata[key]
        return [value] if isinstance(value, str) else [str(v) for v in value]
    raise ValueError(f"target must be 'target' or 'metadata:<key>', not '{spec}'")


def _near(cited: str, gold: str, adjacency: int) -> bool:
    if cited == gold:
        return True
    if adjacency <= 0:
        return False
    c, g = _TRAILING_INT.match(cited), _TRAILING_INT.match(gold)
    if not c or not g or c.group(1) != g.group(1):
        return False
    return abs(int(c.group(2)) - int(g.group(2))) <= adjacency


def _final_answer(completion: str, prefix: str | None) -> str:
    if prefix:
        line_re = rf"^[ \t]*{_prefix_pattern(prefix)}[ \t]*(.+)$"
        lines = re.findall(line_re, completion, re.MULTILINE)
        if lines:
            return str(lines[-1]).strip()
    return completion.strip()
