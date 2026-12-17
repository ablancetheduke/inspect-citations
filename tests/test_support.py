import math
from pathlib import Path

import inspect_ai
import pytest
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessage, GenerateConfig, Model, ModelOutput, get_model
from inspect_ai.scorer import CORRECT, INCORRECT, Target
from inspect_ai.solver import TaskState, generate
from inspect_ai.tool import ToolChoice, ToolInfo

from inspect_citations import cited_support, from_mapping


def mock_model(*replies: str) -> Model:
    return get_model(
        "mockllm/model",
        memoize=False,
        custom_outputs=[ModelOutput.from_content("mockllm/model", r) for r in replies],
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("The text confirms it.\nGRADE: S", CORRECT),
        ("GRADE: U", INCORRECT),
        ("**GRADE:** S", CORRECT),
        ("__GRADE__: U", INCORRECT),
    ],
)
async def test_support_grade(state: TaskState, reply: str, expected: str) -> None:
    score = await cited_support(
        from_mapping({"A": "After 20s"}), model=mock_model(reply)
    )(state, Target("answer"))
    assert score is not None and score.value == expected


@pytest.mark.anyio
@pytest.mark.parametrize("label", ["**ANSWER:**", "__ANSWER__:", "*ANSWER:*"])
async def test_emphasized_answer(state: TaskState, label: str) -> None:
    state.output.completion = f"ANSWER: draft\n{label} After 20s\nPAGE: A"
    score = await cited_support(
        from_mapping({"A": "After 20s"}), model=mock_model("GRADE: S")
    )(state, Target("answer"))
    assert score is not None and score.answer == "After 20s"


@pytest.mark.anyio
async def test_no_grade_is_unscored(state: TaskState) -> None:
    score = await cited_support(
        from_mapping({"A": "After 20s"}), model=mock_model("I cannot decide.")
    )(state, Target("answer"))
    assert score is not None and isinstance(score.value, float)
    assert math.isnan(score.value)


@pytest.mark.anyio
@pytest.mark.parametrize("completion", ["No citation", "PAGE: unknown"])
async def test_no_resolvable_source_skips_grader(
    state: TaskState, completion: str
) -> None:
    state.output.completion = completion
    # An empty mock output sequence raises if Inspect calls the grader.
    score = await cited_support(from_mapping({"A": "text"}), model=mock_model())(
        state, Target("answer")
    )
    assert score is not None and score.value == INCORRECT
    assert score.metadata and score.metadata["resolved"] == []


@pytest.mark.anyio
async def test_prompt_limits_and_final_answer(state: TaskState) -> None:
    prompts: list[str] = []

    def grade(
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        prompts.append(messages[-1].text)
        return ModelOutput.from_content("mockllm/model", "GRADE: S")

    state.output.completion = "Fact: draft\nFact: 20s\nPAGE: unknown, A, B, C, missing"
    grader = get_model("mockllm/model", custom_outputs=grade, memoize=False)
    score = await cited_support(
        from_mapping({"A": "first text", "B": "other text", "C": "extra"}),
        model=grader,
        answer_prefix="Fact:",
        template="{answer}\n{sources}",
        max_chars=5,
        max_sources=2,
    )(state, Target("answer"))
    assert score is not None and score.answer == "20s"
    assert prompts == ["20s\n--- A\nfirst\n\n--- B\nother"]
    assert score.metadata == {
        "cited": ["unknown", "A", "B", "C", "missing"],
        "resolved": ["A", "B"],
        "unresolved": ["unknown", "missing"],
    }


def test_model_none_uses_grader_role(tmp_path: Path) -> None:
    task = Task(
        dataset=[Sample(input="When does the kettle turn off?")],
        solver=generate(),
        scorer=cited_support(from_mapping({"A": "After 20s"}), model=None),
    )
    (log,) = inspect_ai.eval(
        task,
        model=mock_model("ANSWER: After 20s\nPAGE: A", "GRADE: U"),
        model_roles={"grader": mock_model("GRADE: S")},
        log_dir=str(tmp_path),
        display="none",
    )
    assert log.status == "success", log.error
    assert log.samples and log.samples[0].scores
    assert log.samples[0].scores["cited_support"].value == CORRECT
