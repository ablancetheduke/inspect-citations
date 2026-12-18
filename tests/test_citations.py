import pytest
from inspect_ai.scorer import CORRECT, INCORRECT, Target
from inspect_ai.solver import TaskState

from inspect_citations import citation_match, line_citations


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        ("PAGE: draft\nAnswer\n  PAGE: last\nDone", ["last"]),
        ("PAGE: One manual 12, Other manual 5", ["One manual 12", "Other manual 5"]),
        ("PAGE: A., B;, C), `D`, **E**", ["A", "B", "C", "D", "E"]),
        ("PAGE: A, B.\r\n", ["A", "B"]),
        ("PAGE: draft\n**PAGE:** a, b", ["a", "b"]),
        ("__PAGE__: a, b", ["a", "b"]),
        ("_PAGE:_ manual_1", ["manual_1"]),
        ("PAGE:_manual_1", ["_manual_1"]),
        ("There is no PAGE: line", []),
        ("PAGE: draft\nPAGE: ", []),
        ("PAGE: doc_p012; doc_p013", ["doc_p012", "doc_p013"]),
        ("PAGE: a, b; c", ["a", "b", "c"]),
    ],
)
def test_line_citations(completion: str, expected: list[str]) -> None:
    assert line_citations()(completion) == expected


def test_single_separator_keeps_semicolons() -> None:
    assert line_citations(separator=",")("PAGE: a; b, c") == ["a; b", "c"]


def test_custom_citation_format() -> None:
    parse = line_citations(prefix="[Sources]", separator=" | ")
    assert parse("[Sources] A, B | C\nPAGE: D") == ["A, B", "C"]
    assert parse("**[Sources]** A | B") == ["A", "B"]


@pytest.mark.anyio
async def test_match_default_uses_gold_id(state: TaskState) -> None:
    state.metadata["gold_id"] = "A"
    score = await citation_match()(state, Target("B"))
    assert score is not None and score.value == CORRECT


@pytest.mark.anyio
async def test_match_target(state: TaskState) -> None:
    state.metadata["gold_id"] = "B"
    score = await citation_match(target="target")(state, Target("A"))
    assert score is not None and score.value == CORRECT


@pytest.mark.anyio
@pytest.mark.parametrize("gold", ["A", ["B", "A"]])
async def test_match_metadata(state: TaskState, gold: str | list[str]) -> None:
    state.metadata["pages"] = gold
    state.output.completion = "PAGE: X, A"
    score = await citation_match(target="metadata:pages")(state, Target("B"))
    assert score is not None and score.value == CORRECT


@pytest.mark.anyio
async def test_missing_metadata(state: TaskState) -> None:
    with pytest.raises(ValueError, match="gold_id"):
        await citation_match()(state, Target("A"))


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("cited", "distance", "expected"),
    [
        ("manual_00083", 0, CORRECT),
        ("manual_00082", 0, INCORRECT),
        ("manual_00082", 1, CORRECT),
        ("manual_00085", 2, CORRECT),
        ("manual_00086", 2, INCORRECT),
        ("other_00083", 2, INCORRECT),
    ],
)
async def test_match_adjacency(
    state: TaskState, cited: str, distance: int, expected: str
) -> None:
    state.metadata["gold_id"] = "manual_00083"
    state.output.completion = f"PAGE: {cited}"
    score = await citation_match(adjacency=distance)(state, Target("answer"))
    assert score is not None and score.value == expected
