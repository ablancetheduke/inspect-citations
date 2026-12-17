"""Resolving a cited source id to the text the grader should judge."""

from typing import Callable, Mapping

from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
from inspect_ai.solver import TaskState

SourceResolver = Callable[[TaskState, str], "str | None"]
"""Resolve a cited id in the task state to source text, or None if unknown."""


def from_mapping(sources: Mapping[str, str]) -> SourceResolver:
    """Resolve ids from a fixed corpus, e.g. `{"manual_00012": "page text"}`."""

    def mapping_source(state: TaskState, source_id: str) -> str | None:
        return sources.get(source_id)

    return mapping_source


def from_tool_results(tool: str | list[str], arg: str = "page_id") -> SourceResolver:
    """Resolve ids from the tool results the agent actually received.

    Finds calls to `tool` whose `arg` argument equals the cited id and returns
    the text of the matching tool result (the last one if it was read twice).
    Use this when there is no separate corpus, or to judge only what the agent saw.

    Args:
        tool: Name(s) of the tool that returns source text (e.g. `read_page`).
        arg: Name of the tool argument that holds the source id.
    """
    tools = {tool} if isinstance(tool, str) else set(tool)

    def tool_result_source(state: TaskState, source_id: str) -> str | None:
        return tool_texts(state, tools, arg).get(source_id)

    return tool_result_source


def tool_texts(state: TaskState, tools: set[str], arg: str) -> dict[str, str]:
    """Map source id -> text of the latest result of a call to one of `tools`."""
    call_ids: dict[str, str] = {}
    texts: dict[str, str] = {}
    for message in state.messages:
        if isinstance(message, ChatMessageAssistant):
            for call in message.tool_calls or []:
                if call.function in tools and arg in call.arguments:
                    call_ids[call.id] = str(call.arguments[arg]).strip()
        elif isinstance(message, ChatMessageTool) and message.tool_call_id in call_ids:
            if message.error is None:
                texts[call_ids[message.tool_call_id]] = message.text
    return texts
