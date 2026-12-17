import pytest
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
from inspect_ai.scorer import CORRECT, INCORRECT, Target
from inspect_ai.solver import TaskState
from inspect_ai.tool import ToolCall, ToolCallError

from inspect_citations import cited_read, from_mapping, from_tool_results


def add_read(
    state: TaskState,
    page_id: str,
    text: str = "page text",
    *,
    tool: str = "read_page",
    arg: str = "page_id",
    failed: bool = False,
) -> None:
    call = ToolCall(
        id=str(len(state.messages)), function=tool, arguments={arg: page_id}
    )
    state.messages.extend(
        [
            ChatMessageAssistant(content="", tool_calls=[call]),
            ChatMessageTool(
                tool_call_id=call.id,
                function=tool,
                content=text,
                error=ToolCallError(type="timeout", message="Timed out")
                if failed
                else None,
            ),
        ]
    )


def test_mapping(state: TaskState) -> None:
    resolve = from_mapping({"A": "text"})
    assert resolve(state, "A") == "text"
    assert resolve(state, "unknown") is None


def test_tool_results_use_latest_success_per_id(state: TaskState) -> None:
    resolve = from_tool_results(["read", "open"], arg="doc")
    add_read(state, "A", "old", tool="read", arg="doc")
    add_read(state, "A", "new", tool="open", arg="doc")
    add_read(state, "A", "error", tool="read", arg="doc", failed=True)
    add_read(state, "A", "snippet", tool="search", arg="doc")
    add_read(state, "B", "other", tool="read", arg="doc")
    assert resolve(state, "A") == "new"
    assert resolve(state, "B") == "other"
    assert resolve(state, "unknown") is None


@pytest.mark.anyio
async def test_all_citations_read(state: TaskState) -> None:
    state.output.completion = "PAGE: A, B"
    add_read(state, "B")
    add_read(state, "A")
    score = await cited_read()(state, Target("answer"))
    assert score is not None and score.value == CORRECT


@pytest.mark.anyio
async def test_unread_citations(state: TaskState) -> None:
    state.output.completion = "PAGE: A, B, C"
    add_read(state, "A")
    add_read(state, "B", tool="search_pages")
    score = await cited_read()(state, Target("answer"))
    assert score is not None and score.value == INCORRECT
    assert score.metadata and score.metadata["unread"] == ["B", "C"]


@pytest.mark.anyio
async def test_no_citations(state: TaskState) -> None:
    add_read(state, "A")
    state.output.completion = "No answer"
    score = await cited_read()(state, Target("answer"))
    assert score is not None and score.value == INCORRECT


@pytest.mark.anyio
async def test_failed_read_does_not_count(state: TaskState) -> None:
    add_read(state, "A", failed=True)
    assert from_tool_results("read_page")(state, "A") is None
    score = await cited_read()(state, Target("answer"))
    assert score is not None and score.value == INCORRECT
    assert score.metadata and score.metadata["unread"] == ["A"]


@pytest.mark.anyio
async def test_multiple_read_tools(state: TaskState) -> None:
    state.output.completion = "PAGE: A, B"
    add_read(state, "A", tool="read", arg="doc")
    add_read(state, "B", tool="open", arg="doc")
    score = await cited_read(tool=["read", "open"], arg="doc")(state, Target("answer"))
    assert score is not None and score.value == CORRECT
