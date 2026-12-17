# ResearchAgent

**Source:** `app/agent/research_agent.py`, `app/agent/reference_sources.py`, `app/agent/evidence_graph.py`
**Entry point:** `await ResearchAgent(settings).run(task: str, max_iterations: int = 8) -> ResearchResponse`

## Responsibility

Retrieve real scholarly evidence for a topic, extract only abstract-supported claims and limitations, score audience relevance, and return a `ResearchBrief` backed by an `EvidenceGraph`. It never writes scripts or generates media.

## Execution modes

- **With `OPENAI_API_KEY`:** `ReActEngine` prompts an LLM with the registered tool JSON schemas and loops `Thought → Action → Observation` until `final` or a stop condition (up to 2 decision-parse failures tolerated before falling back to the offline policy).
- **Keyless (`ResearchOfflinePolicy`):** state-driven tool selection. Routes AI/preprint tasks to arXiv and general psychology/science tasks to OpenAlex (`is_arxiv_task`).

## Registered tools

| Tool | Args model | Constraints | Side effects / output |
|---|---|---|---|
| `search_arxiv` | `ArxivSearchArgs` | `query` 2–160 chars; `max_results` 1–6 | Stores `artifacts["papers"]`; space-separated boolean arXiv query |
| `fetch_paper` | `FetchPaperArgs` | `arxiv_id` matching `^\d{4}\.\d{4,5}(v\d+)?$` | Stores `artifacts["fetched"][arxiv_id]` |
| `extract_claims` | `ExtractClaimsArgs` | `arxiv_id` format | Extracts ≤3 contribution claims and ≤3 limitations from abstract |
| `search_references` | `SearchReferencesArgs` | `query` 2–160 chars; `max_results` 1–6 | Queries OpenAlex (`has_abstract:true,is_retracted:false`), pins canonical evergreen DOIs |
| `fetch_reference` | `FetchReferenceArgs` | `reference_id` 3–80 chars | Verifies OpenAlex record by ID |
| `extract_reference_claims` | `ExtractReferenceClaimsArgs` | `reference_id` 3–80 chars | Extracts verbatim findings/limitations from reference abstract |
| `assess_relevance` | `AssessRelevanceArgs` | `arxiv_id` XOR `reference_id` | Stores 0.40–0.98 relevance score + audience framing |

## Error recovery & stopping

- Tool timeouts: 25s for search/fetch, 10s for extraction/relevance. Errors become `ERROR: ...` observations.
- `StopController`: `max_iterations` clamped to `[1, 10]`, 150s wall-clock deadline, and 3× identical `(action, arguments)` stop.
- **Fetch-failure fallback:** if `search_*` succeeded but `fetch_*` repeatedly fails, `build_brief_from_state` / `build_reference_brief` falls back to the retrieved search abstract rather than crashing, keeping `sources_verified` accurate and lowering confidence.

## Output (`ResearchBrief`)

`topic`, `title`, `summary`, `sources` (1–5 URLs), `verified_claims` (1–8 verbatim claims with `source_url` + `evidence`), `limitations` (≤5), `audience_relevance`, `content_angles`, `suggested_hook`, `confidence` (0–1), `evidence_graph`, and `evidence_metrics`.

## Known limitations

- Extracts claims via marker-sentence heuristics, not full-paper PDF parsing.
- OpenAlex records without abstracts are skipped.
- Cross-source `CORROBORATES` edges require similarity ≥ 0.38 across distinct URLs with matching polarity.
