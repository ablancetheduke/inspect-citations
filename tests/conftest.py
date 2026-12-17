import pytest
from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput
from inspect_ai.solver import TaskState


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def state() -> TaskState:
    question = "When does the kettle turn off?"
    return TaskState(
        model=ModelName("mockllm/model"),
        sample_id="q1",
        epoch=1,
        input=question,
        messages=[ChatMessageUser(content=question)],
        output=ModelOutput.from_content("mockllm/model", "ANSWER: After 20s\nPAGE: A"),
    )
