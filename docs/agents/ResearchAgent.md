# ResearchAgent

**Source:** `app/agent/research_agent.py`, `app/agent/discovery/`, `app/agent/reference_sources.py`, `app/agent/evidence_graph.py`
**Entry point:** `await ResearchAgent(settings).run(task: str, max_iterations: int = 8) -> ResearchResponse`

## Responsibility

Investigate a topic from several independent sources, notice what is still missing, extract only abstract-supported claims and limitations, and return a `ResearchBrief` backed by an `EvidenceGraph`. It never writes scripts or generates media.

## How a run works

1. Claude calls `discover` with 2-4 research questions and up to 4 searches. Each search names a source, a query, a perspective (`evidence`, `critical`, `practical`, `human`) and the question it serves.
   For a definition question with no encyclopedia search yet, `discover` adds one Wikipedia search itself (`[reference_first]` in the search log): papers assume a definition instead of stating it.
2. Sources are searched in parallel. Records are normalized and merged with duplicates. `EvidenceJudge.screen` (one model call) judges which new records fit the topic and which questions they serve; the rest are dropped.
3. `extract_evidence` quotes findings and limitations from up to 5 abstracts. `EvidenceJudge.review` (one model call) then judges what each claim answers, whether its result speaks for or against the topic, and which claims from different sources agree or contradict. Sources with opposite results on the topic are always linked as contradicting. It names existing claims only, so it cannot add evidence, and a claim keeps its first verdict.
4. Every observation starts with `RESEARCH STATUS`: which claims answer which question, agreement, gaps and useful next steps. The prompt shows only the newest status; the saved trace keeps all of them.
5. When the model returns `final`, `final_check` evaluates the criteria again without changing the evidence. If a useful step remains, the engine sends the agent back (at most twice in a row). If the agent still insists, `stop_reason` is `final_answer_with_open_gaps`.
6. The brief is built from the claims that answer something. `final` contributes only the primary source, irrelevant papers, and the wording of title, hook and angles.

The judge adds one model call to each `discover` that finds something new and one to each `extract_evidence`. If it fails, the run stops (`ALLOW_OFFLINE_FALLBACK=false`); with fallback on, shared wording is used and confidence is capped.

Without a model (test suite only, `ALLOW_OFFLINE_FALLBACK=true`), `ResearchOfflinePolicy` follows the older single-source route: arXiv for AI topics, OpenAlex for the rest.

## Sources

| Source | Record kind | Can support a claim? |
|---|---|---|
| OpenAlex, Crossref, Semantic Scholar | `peer_reviewed`, `preprint` or `scholarly_other`, as the index states it | Yes |
| `openalex_cited` | as OpenAlex; the most-cited works with every keyword in title or abstract (at least 50 citations) | Yes |
| arXiv | `preprint`; every keyword must appear in the title or abstract | Yes |
| Wikipedia, MediaWiki textbooks | `reference_work` (secondary source) | Yes |
| GitHub | `implementation` | No, `CONTEXT` node |
| Hacker News | `discussion` | No, `CONTEXT` node |

To add a source, write an async `search(query, limit) -> list[DiscoveredItem]` in `discovery/sources.py` and register it in `default_registry`. List it in `discovery/planning.py` if the planner should suggest it.

**Narrow sources (definition tasks only).** For "what is X", a source whose title narrows the subject with words the person did not ask about ("LLMs *for Arabic*", "*Quantum* machine learning", "Attention *(machine learning)*") is ranked lower (×0.6), marked `NARROW (...)` in what the agent sees, and its claims never answer the topic or a definition question; they still answer the sub-questions they fit (judged by `scope` in the evidence record). Words from the task, the questions and the subject's other names are never narrowing. For "does X do Y", the topic confirmation judges the study's setting instead. The planner suggests `openalex_cited` for surveys, reviews and well-known limits.

Every new DOI is checked against Crossref's retraction data (which includes Retraction Watch), and retracted papers are dropped. If that check fails, the papers stay and `retraction_unchecked` in the discovery report names them. arXiv-only papers have no Crossref record, so only their title is checked.

Without `SEMANTIC_SCHOLAR_API_KEY`, Semantic Scholar is suggested last and tried only once per search.

## Completion criteria (`ResearchCompletionEvaluator`)

- `topic_answered`: at least one claim answers the topic itself.
- `questions_covered`: each question is answered by a claim. Code or discussions may answer practical and human questions.
- `independent_evidence`: at least 2 independent teams answer the topic. Sources that share an author are one team. A review or meta-analysis joins the team of one read study it may summarise (same subject by title, published no later), and that study is listed in `may_summarise` on its source record. Whether the review really includes the study is unknown without its reference list, so it never counts as an extra confirmation.
- `cross_checked`: a claim on the topic is confirmed or contradicted by an independent source.
- `critical_view_sought`: at least one search for limits or contradicting results was answered.
- `beyond_reference_work`: at least one source that answers the topic is not a reference work (encyclopedia or textbook page).

Not every answer type needs every criterion (`REQUIRED_CRITERIA` in `planning.py`). A definition needs `topic_answered`, `questions_covered` and `beyond_reference_work`: no second team, but never an encyclopedia page alone. An explanation adds `independent_evidence` and `critical_view_sought`. Empirical and open questions need all six. Two reference works never suffice even when they come from different wikis.

`complete` means all required criteria hold. `saturated` means one fails, but two rounds in a row brought almost nothing new, the budget is spent, or no source is answering. Otherwise the status is `continue`. The number of documents is never a criterion.

## Evaluation

- **Relevance** (matches the topic and query) and **quality** (45% credibility, 35% methodology, 20% strength of the stated findings) are separate scores. Stars, points and comments never count towards quality. Recency is reported but not scored.
- **Duplicates** are matched by DOI, version-free arXiv ID, or title plus author. The published version's metadata wins, and all original IDs are kept.
- **Relevance** comes from the judge (0.9 direct, 0.6 partial). Shared words are only used without a model.
- **Confidence** (`evidence_confidence` in `evidence_graph.py`) says how well the evidence answers the topic. `confidence_reasons` in the brief explains it. It is 0.2 when nothing answers the topic. Otherwise it adds up quality, independent sources, coverage, critical view and corroboration, under these caps: 0.55 for one independent source, 0.64 when no claim on the topic is confirmed, 0.60 when sources contradict each other, 0.60 when agreement was estimated from wording. Below 0.65 the writer is told to qualify the claims.
- **Claim nodes** carry `verification` (`corroborated`, `contested` or `single_source`), `confirmed_by`, `disputed_by` and `answers`.

## Limits and failure handling

| Limit | Value |
|---|---|
| Tool calls / wall clock | `max_iterations` (1-10) / 240 s |
| Searches per run / per call | 12 / 4 |
| One search / one `discover` call | 15 s / 35 s (tool timeout 120 s, including screening) |
| Retries | 1 for Crossref, Semantic Scholar, GitHub and Hacker News; up to 3 for arXiv and OpenAlex |
| Cooldown | `Retry-After`, or 60 s after a rate limit; 120 s after 2 failures in a row |
| Cache | `output/.discovery_cache`, `DISCOVERY_CACHE_HOURS` (24; 0 = off), successful searches only |

A failed source costs only its own results. If every source fails, the run stops with an error that names the causes.

## Registered tools

`discover`, `extract_evidence`, and the single-source tools `search_arxiv`, `fetch_paper`, `extract_claims`, `search_references`, `fetch_reference`, `extract_reference_claims`, `assess_relevance`. Results of all of them feed the same brief.

## Output

`ResearchResponse.brief` is a `ResearchBrief`. `ResearchResponse.discovery` holds the questions, criteria, search log, per-source latency, duplicate rate, provenance rate and contradiction count. Pipeline runs save it as `output/<run>/discovery_report.json`.

## Known limitations

- Claims come from abstracts, selected by wording patterns; full papers are not read.
- "Peer reviewed" means the index lists the work in a journal or proceedings. It is not checked further.
- Relevance, answers and agreement are judged by the configured model and are only as good as that model. The agent can still discard papers through `irrelevant_ids`.
- If no indexed abstract answers the topic, the run still returns a brief, with confidence 0.2.
- Authors are matched by name, so namesakes can make independent papers look dependent.
- Without API keys, OpenAlex (daily budget per IP) and Semantic Scholar (shared limit) are often unavailable.
