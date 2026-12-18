# Changelog

All notable changes to `inspect-citations` will be documented in this file.

## [0.1.0] - Unreleased

### Added

- Citation parsing via `CitationParser` protocol and `line_citations()` (splits on `,` or `;` by default).
- Source resolution via `SourceResolver` protocol, `from_mapping()`, and `from_tool_results()`.
- Scorers: `citation_match()` (exact and optional adjacent-ID matching), `cited_read()` (deterministic tool-call verification), and `cited_support()` (LLM-judged evidence support over cited sources).
- `agreement()` utility for comparing logged scorer verdicts against labeled CSVs (`n`, `accuracy`, `kappa`, `confusion`, `disagreements`, `missing`).
- Inspect AI scorer entry point registration (`inspect_citations._registry`).
- Runnable offline example in `examples/toy_manual/`.
