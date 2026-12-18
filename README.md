# inspect-citations

`inspect-citations` is an [Inspect AI](https://inspect.aisi.org.uk/) extension providing citation-grounding scorers for evaluations where an agent answers from retrieved sources (pages, documents, or passages) and cites them by ID. It includes deterministic citation checks (`citation_match`, `cited_read`), an LLM-judged evidence-support scorer (`cited_support`), and an `agreement()` utility to validate scorer outputs against labeled CSVs.

## Why

Exact-ID citation scoring (`cited == gold`) undercounts retrieval agents whenever the same answer appears in more than one source or spans adjacent pages. In the author's 102-question product-manual evaluation of a DeepSeek agent (`deepseek-flash`, also used as the grader), 75 answers cited the labeled page (0.74). Of the 27 that did not, 20 cited a different page that still supported the answer. `cited_support` scored 93 of 102 (0.91): the 20 recovered answers plus 73 of the 75 exact matches (the grader judged 2 exact matches unsupported). (The underlying PM209 study corpus is not redistributable.)

## Comparison with `inspect-claim-support`

[`inspect-claim-support`](https://github.com/avalyset/inspect-claim-support) checks whether a claimed answer is substantiated by the full agent transcript. `inspect-citations` instead evaluates the specific source IDs the agent cites in its final answer, adds deterministic checks (`citation_match` and `cited_read`) that require no judge model, and includes an `agreement()` helper for comparing logged scorer verdicts against reference labels.

## Installation

```bash
pip install inspect-citations
```

Or install directly from Git:

```bash
pip install git+https://github.com/ablancetheduke/inspect-citations.git
```

Requires Python >= 3.11.

## Usage

### Scorers and resolvers

The package provides a default line-based citation parser (`line_citations(prefix="PAGE:", separator=(",", ";"))`, which accepts either separator), two source resolvers (`from_mapping` for an in-memory corpus and `from_tool_results` for text the agent actually retrieved via tool calls), and three scorers:

- `citation_match(parser=line_citations(), target="metadata:gold_id", adjacency=0)`: deterministic check that at least one cited ID matches the gold ID (reading `state.metadata[key]` for `"metadata:<key>"` or `Target.text` for `"target"`). Setting `adjacency > 0` also matches IDs sharing a prefix whose trailing integer is within `±adjacency` (e.g., `manual_00082` and `manual_00083`).
- `cited_read(parser=line_citations(), tool="read_page", arg="page_id")`: deterministic check that every cited ID was passed to `tool` before the final answer; scores `INCORRECT` if nothing is cited and lists unread IDs in the explanation.
- `cited_support(resolver, parser=line_citations(), answer_prefix="ANSWER:", model=None, max_sources=3, max_chars=6000)`: LLM-judged check that the resolved text of the cited sources supports the agent's answer to the question. Abstentions ("not found") and missing/unknown citations score `INCORRECT` (with no model call if no known source is cited). If `model=None`, uses the `"grader"` model role when bound, otherwise the model under evaluation. Unparseable grader output returns `Score.unscored()`.

```python
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.solver import generate, use_tools
from inspect_citations import (
    citation_match,
    cited_read,
    cited_support,
    from_mapping,
    from_tool_results,
    line_citations,
)

PAGES = {
    "aurora_k2_02": "Auto shut-off activates 20 seconds after boiling.",
    "aurora_k2_09": "Boil-dry protection cuts power if filled below 0.3 L.",
}


@task
def manual_qa() -> Task:
    return Task(
        dataset=[
            Sample(
                id="q1",
                input="When does auto shut-off activate?",
                target="20 seconds after boiling.",
                metadata={"gold_id": "aurora_k2_02"},
            )
        ],
        solver=[use_tools(...), generate()],
        scorer=[
            citation_match(target="metadata:gold_id", adjacency=1),
            cited_read(tool="read_page", arg="page_id"),
            cited_support(from_mapping(PAGES)),
            # Or resolve from what the agent actually read via tool calls:
            # cited_support(from_tool_results("read_page", arg="page_id")),
        ],
    )
```

See [examples/toy_manual/task.py](https://github.com/ablancetheduke/inspect-citations/blob/main/examples/toy_manual/task.py) for a runnable example over an invented 12-page kettle manual. Run it with any tool-calling model; `mockllm/model` runs offline but cites nothing, so every scorer returns I:

```bash
inspect eval examples/toy_manual/task.py --model <provider/model> --model-role grader=<provider/model>
```

### Validating a scorer with `agreement()`

`agreement()` compares a scorer's verdicts in a saved Inspect eval log against a CSV of reference labels (`0`/`1`), returning an `AgreementResult` (`n`, `accuracy`, `kappa`, `confusion`, `disagreements`, `missing`; `missing` lists labeled ids with no scored sample in the log):

```python
from inspect_citations import agreement

result = agreement(
    log="logs/my_eval.eval",
    scorer="cited_support",
    labels="validation/labels.csv",
    id_column="id",
    label_column="label",
)
print(f"n={result.n} accuracy={result.accuracy:.2f} kappa={result.kappa:.2f}")
print("confusion:", result.confusion)
print("disagreements:", result.disagreements)
```

## Validation

On the author's 102-question PM209 product-manual study (data not redistributable):

- **Exact-page vs. cited support (`deepseek-flash`, 102 questions):** exact-page citation scored `0.74` (75/102), while `cited_support` scored `0.91` (93/102). 20 of the 27 exact-match misses cited a different page that supported the answer, and 2 of the 75 exact matches were judged unsupported.
- **`cited_support` vs. adjudicated reference labels (60 samples):** agreement `0.93`, Cohen's kappa `0.74`. The 60 reference labels were produced by two independent LLM annotators, with 5 contested samples resolved by a rule set by the author; no from-scratch human labels were collected.

## Limitations

- `cited_support` depends on an LLM judge and inherits judge variance, prompt sensitivity, and potential self-preference bias if the same model acts as both agent and grader.
- The reported validation agreement (0.93, kappa 0.74) is against two LLM annotators with rule-based adjudication, not independent human from-scratch annotations.
- Source resolution is text-only and truncates each resolved source to `max_chars` (default 6,000) across at most `max_sources` (default 3) cited IDs; information present only in images or omitted by OCR cannot be verified.
- `line_citations()` assumes the agent emits cited IDs on a prefixed line (default `PAGE:`). Custom output formats require a custom `CitationParser`.

## License

MIT. See [LICENSE](LICENSE).
