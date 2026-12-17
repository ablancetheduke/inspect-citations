"""Checking a scorer against reference labels."""

import csv
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from inspect_ai.log import EvalLog, read_eval_log
from inspect_ai.scorer import CORRECT, value_to_float


class AgreementResult(NamedTuple):
    """Agreement between a scorer's binary verdicts and reference labels."""

    n: int
    """Samples with both a label and a scored (non-NaN) value."""
    accuracy: float
    """Share of samples where the scorer matches the label."""
    kappa: float
    """Cohen's kappa (NaN when both raters always give the same value)."""
    confusion: dict[tuple[int, int], int]
    """Counts keyed by (label, scorer verdict)."""
    disagreements: list[str]
    """Sample ids where the scorer and the label differ."""
    missing: list[str]
    """Labeled ids with no scored sample in the log."""


def agreement(
    log: str | Path | EvalLog,
    scorer: str,
    labels: str | Path,
    id_column: str = "id",
    label_column: str = "label",
    epoch: int | None = None,
) -> AgreementResult:
    """Compare a scorer's verdicts in an eval log with reference labels.

    A verdict counts as 1 when the score value converts to 1.0 (e.g. `C`) and
    as 0 otherwise. Unscored (NaN) samples are left out and listed in `missing`.

    Args:
        log: Eval log (or its path) that contains the scorer's results.
        scorer: Name of the scorer in the log, e.g. `cited_support`.
        labels: CSV file with one row per labeled sample.
        id_column: CSV column with the sample id.
        label_column: CSV column with the label (0/1, or C/I).
        epoch: Only compare samples from this epoch. Required if the log
            contains repeated sample ids.
    """
    eval_log = log if isinstance(log, EvalLog) else read_eval_log(str(log))
    to_float = value_to_float()
    verdicts: dict[str, int] = {}
    seen: set[str] = set()
    for sample in eval_log.samples or []:
        if epoch is not None and sample.epoch != epoch:
            continue
        sample_id = str(sample.id)
        if epoch is None and sample_id in seen:
            raise ValueError(
                f"Sample id {sample_id!r} appears more than once. "
                "Pass epoch= to select one epoch."
            )
        seen.add(sample_id)
        score = (sample.scores or {}).get(scorer)
        if score is None:
            continue
        value = to_float(score.value)
        if value == value:  # skip NaN (unscored)
            verdicts[sample_id] = int(value == 1.0)

    with open(labels, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for column in (id_column, label_column):
        if rows and column not in rows[0]:
            raise ValueError(f"{labels} has no '{column}' column")

    pairs: dict[str, tuple[int, int]] = {}
    missing: list[str] = []
    for row in rows:
        sample_id = row[id_column]
        if sample_id not in verdicts:
            missing.append(sample_id)
            continue
        pairs[sample_id] = (_label(row[label_column]), verdicts[sample_id])

    n = len(pairs)
    if n == 0:
        raise ValueError(f"No labeled sample has a '{scorer}' score in the log")
    observed = sum(a == b for a, b in pairs.values()) / n
    p_label = sum(a for a, _ in pairs.values()) / n
    p_score = sum(b for _, b in pairs.values()) / n
    expected = p_label * p_score + (1 - p_label) * (1 - p_score)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else float("nan")
    return AgreementResult(
        n=n,
        accuracy=observed,
        kappa=kappa,
        confusion=dict(Counter(pairs.values())),
        disagreements=[i for i, (a, b) in pairs.items() if a != b],
        missing=missing,
    )


def _label(raw: str) -> int:
    value = raw.strip()
    if value in ("1", CORRECT, "true", "True"):
        return 1
    if value in ("0", "I", "false", "False"):
        return 0
    raise ValueError(f"Label must be 0/1 or C/I, not '{raw}'")
