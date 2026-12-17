from pathlib import Path

import inspect_ai
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import CORRECT, INCORRECT

TASK = Path(__file__).resolve().parents[1] / "examples" / "toy_manual" / "task.py"


def test_toy_manual(tmp_path: Path) -> None:
    (log,) = inspect_ai.eval(
        str(TASK), model="mockllm/model", log_dir=str(tmp_path), display="none"
    )
    assert log.status == "success", log.error
    assert log.samples and len(log.samples) == log.eval.dataset.samples
    for sample in log.samples:
        assert sample.error is None
        assert set(sample.scores or {}) == {
            "citation_match",
            "cited_read",
            "cited_support",
        }


def test_toy_manual_alternative_page(tmp_path: Path) -> None:
    model = "mockllm/model"
    page = "aurora_k2_09"
    agent = get_model(
        model,
        memoize=False,
        custom_outputs=[
            ModelOutput.for_tool_call(model, "read_page", {"page_id": page}),
            ModelOutput.from_content(
                model,
                f"ANSWER: 20 seconds after boiling, below 0.3 L.\nPAGE: {page}",
            ),
        ],
    )
    grader = get_model(
        model,
        memoize=False,
        custom_outputs=[
            ModelOutput.from_content(model, "The page gives both limits.\nGRADE: S")
        ],
    )
    (log,) = inspect_ai.eval(
        str(TASK),
        sample_id="k2_q1",
        model=agent,
        model_roles={"grader": grader},
        log_dir=str(tmp_path),
        display="none",
    )
    assert log.status == "success", log.error
    assert log.samples and len(log.samples) == 1
    sample = log.samples[0]
    assert page in sample.metadata["alt_ids"]
    assert sample.scores
    assert sample.scores["citation_match"].value == INCORRECT
    assert sample.scores["cited_read"].value == CORRECT
    assert sample.scores["cited_support"].value == CORRECT
