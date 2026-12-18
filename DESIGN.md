# inspect-citations: design

Scorers for Inspect AI evaluations where an agent answers from sources (pages, documents, passages) and cites them by id.

Motivation: exact-id citation scoring (`cited == gold`) undercounts agents when the same answer appears in several sources. On a 102-question product-manual eval, 20 of 27 exact-match misses by one agent cited a different page that did support the answer. This package scores **what the agent cited**, not only whether the citation matches a label.

How it differs from `inspect-claim-support`: that scorer checks whether a claim is supported by the whole transcript. This package checks the specific sources the agent cites, adds deterministic citation checks that need no judge model, and ships a utility to validate a scorer against labels.

## Package layout

```
src/inspect_citations/
  __init__.py        public API re-exports
  _citations.py      citation parsing: CitationParser protocol, line_citations()
  _sources.py        source resolution: SourceResolver protocol, from_mapping(), from_tool_results()
  _scorers.py        citation_match(), cited_read(), cited_support()
  _agreement.py      agreement(): compare a scorer in an eval log with labels (CSV) -> accuracy, kappa, confusion
  _registry.py       inspect_ai entry point (scorers registered by name)
tests/
examples/toy_manual/  tiny self-written corpus + task showing all scorers (no third-party data)
```

## Public API

```python
CitationParser = Callable[[str], list[str]]          # completion -> cited source ids
SourceResolver = Callable[[TaskState, str], str | None]  # (state, id) -> source text, None if unknown

def line_citations(prefix: str = "PAGE:", separator: str | Sequence[str] = (",", ";")) -> CitationParser
    # ids on the LAST line starting with `prefix`; split on the separator(s) only, not spaces (ids may contain spaces);
    # strip whitespace and trailing punctuation . ; ) ` *

def from_mapping(sources: Mapping[str, str]) -> SourceResolver
def from_tool_results(tool: str | list[str], arg: str = "page_id") -> SourceResolver
    # text of the tool result whose call had arguments[arg] == id (the agent actually saw it); last one wins

@scorer(metrics=[accuracy(), stderr()])
def citation_match(parser=line_citations(), target: str = "metadata:gold_id", adjacency: int = 0)
    # CORRECT if any cited id equals the gold id. target "metadata:<key>" reads state.metadata[key]
    # (str or list[str]); "target" reads the sample Target (each target string is a gold id). adjacency>0: ids sharing a prefix and with a
    # trailing integer within +-adjacency also match (e.g. manual_00082 vs manual_00083).

@scorer(metrics=[accuracy(), stderr()])
def cited_read(parser=line_citations(), tool: str | list[str] = "read_page", arg: str = "page_id")
    # deterministic, no model: CORRECT if every cited id was passed to `tool` before the final answer.
    # INCORRECT if nothing cited. explanation lists unread ids.

@scorer(metrics=[accuracy(), stderr()])
def cited_support(resolver: SourceResolver, parser=line_citations(), answer_prefix: str | None = "ANSWER:",
                  model: str | Model | None = None, max_sources: int = 3, max_chars: int = 6000,
                  template: str = DEFAULT_TEMPLATE)
    # LLM-judged: CORRECT if the text of the cited sources supports the agent's answer to the question.
    # Abstentions ("not found") are not supported. No cited/known source -> INCORRECT, no model call.
    # model=None -> model role "grader" if bound, else the model under evaluation.
    # Grader output without a parseable "GRADE: S|U" -> Score.unscored() (instrument failure, not a model error).
    # Score.metadata: cited ids, resolved ids, unresolved ids.

def agreement(log: str | EvalLog, scorer: str, labels: str | Path, id_column="id", label_column="label") -> AgreementResult
    # NamedTuple: n, accuracy, kappa, confusion: dict[(label, score), count], disagreements: list[id],
    # missing: list[id] (labeled ids with no scored sample)
```

Conventions: Python >= 3.11, strict typing (mypy), ruff, Google docstrings, pytest with `mockllm/model` (no API keys in tests), MIT license, `[project.entry-points.inspect_ai] inspect_citations = "inspect_citations._registry"`.

## Validation in the author's PM209 study (data not redistributable)
cited_support vs adjudicated labels on 60 samples: agreement 0.93, Cohen's kappa 0.74 (two independent LLM annotators, 5 contested samples resolved by a rule set by the author). Exact-page scoring 0.74 (75/102) -> cited support 0.91 (93/102: 20 recovered misses plus 73 of 75 exact matches) for deepseek-flash on 102 questions.
