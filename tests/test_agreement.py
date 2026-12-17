import math
from pathlib import Path

import pytest
from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec
from inspect_ai.scorer import CORRECT, INCORRECT, Score

from inspect_citations import agreement


@pytest.fixture
def log() -> EvalLog:
    verdicts = [
        Score(value=CORRECT),
        Score(value=CORRECT),
        Score(value=CORRECT),
        Score(value=INCORRECT),
        Score(value=INCORRECT),
        Score(value=CORRECT),
        Score.unscored(reason="No grade"),
        None,
    ]
    return EvalLog(
        eval=EvalSpec(
            created="2026-01-01T00:00:00Z",
            task="manual",
            dataset=EvalDataset(samples=len(verdicts)),
            model="mockllm/model",
            config=EvalConfig(),
        ),
        samples=[
            EvalSample(
                id=i,
                epoch=1,
                input="Question",
                target="Answer",
                scores={"cited_support": score} if score else {},
            )
            for i, score in enumerate(verdicts, start=1)
        ],
    )


def test_agreement(log: EvalLog, tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "id,label\n1,C\n2,1\n3,1\n4,I\n5,0\n6,I\n7,C\n8,I\n9,C\n",
        encoding="utf-8",
    )
    result = agreement(log, "cited_support", labels)
    assert result.n == 6
    assert result.accuracy == pytest.approx(5 / 6)
    assert result.kappa == pytest.approx(2 / 3)
    assert result.confusion == {(1, 1): 3, (0, 0): 2, (0, 1): 1}
    assert result.disagreements == ["6"]
    # Unscored, missing the requested scorer, and absent from the log.
    assert result.missing == ["7", "8", "9"]


def test_agreement_requires_epoch_for_repeated_ids(
    log: EvalLog, tmp_path: Path
) -> None:
    assert log.samples
    log.samples.append(
        EvalSample(
            id=1,
            epoch=2,
            input="Question",
            target="Answer",
            scores={"cited_support": Score(value=INCORRECT)},
        )
    )
    labels = tmp_path / "labels.csv"
    labels.write_text("id,label\n1,C\n2,C\n", encoding="utf-8")
    with pytest.raises(ValueError, match="epoch="):
        agreement(log, "cited_support", labels)

    first = agreement(log, "cited_support", labels, epoch=1)
    assert first.n == 2 and first.accuracy == 1
    second = agreement(log, "cited_support", labels, epoch=2)
    assert second.n == 1 and second.accuracy == 0
    assert second.disagreements == ["1"]
    assert second.missing == ["2"]


def test_agreement_utf8_bom(log: EvalLog, tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text("id,label\n1,C\n4,I\n", encoding="utf-8-sig")
    result = agreement(log, "cited_support", labels)
    assert result.n == 2 and result.accuracy == 1


def test_custom_columns_and_constant_labels(log: EvalLog, tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text("sample,supported\n1,1\n2,C\n", encoding="utf-8")
    result = agreement(
        log, "cited_support", labels, id_column="sample", label_column="supported"
    )
    assert result.n == 2
    assert result.accuracy == 1
    assert math.isnan(result.kappa)


@pytest.mark.parametrize(
    ("csv", "message"),
    [
        ("id,label\n1,maybe\n", "maybe"),
        ("id,other\n1,C\n", "no 'label' column"),
        ("other,label\n1,C\n", "no 'id' column"),
        ("id,label\n99,C\n", "No labeled sample"),
        ("id,label\n7,C\n", "No labeled sample"),
    ],
)
def test_invalid_labels(log: EvalLog, tmp_path: Path, csv: str, message: str) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text(csv, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        agreement(log, "cited_support", labels)
