# Diagnosis: the failed "What is machine learning?" investigation

Date: 2026-12-21. Run: `20261221-145022-investigation-what-is-a-machine-learning` (subject "what is a Machine Learning ?",
budget 8, model `gemini-3.5-flash-lite`). The run is rebuilt from `output/control_center.db` (events 810-847) and the
code as it stands in the working tree. No code was changed for this diagnosis.

## Timeline

| Time (UTC) | Step | What happened |
|---|---|---|
| 14:50:22 → 14:50:57 | decision 1 (35 s) | Agent proposes 4 questions and 3 searches |
| 14:50:57 | plan | `validate_plan` adds "What is machine learning, and what defines it?" and gives 5 questions |
| 14:51:07 | discover | 12 results returned: 2 kept, 10 marked off-topic by the model screen |
| 14:52:39 | extract_evidence (87 s) | 3 claims; one claim answers "the topic, Q1, Q2, Q5" |
| 14:52:41 | discover | Exact repeat of an earlier query, so it is skipped (1 ms) |
| 14:52:51 | final | Rejected: Q3 is open |
| 14:52:53 | discover | "machine learning major limitations": 0 of 4 kept |
| 14:53:03 | final | Rejected again |
| 14:53:05 | discover | arxiv "machine learning limitations": 0 of 4 kept, so the status is **saturated** |
| 14:53:29 | decision 8 (15 s) | `HTTPStatusError 400`: the run is marked `failed` and no report is written |

## A. Research planning: overlapping questions and a required "human" question

**Root cause.** `question_kind` in `app/agent/discovery/planning.py` takes the first regex rule that matches:
- The agent's question "What is the core definition and mechanism of machine learning?" contains "mechanism", so it is
  classed `mechanism`, not `definition`.
- `validate_plan` then sees no definition question and inserts its own "What is machine learning, and what defines
  it?". That gives Q1 and Q2, which overlap.
- Nothing compares the meaning of two questions, so the overlap was never caught.

"How do human-machine interactions shape the adoption…" contains "how", so it is classed `mechanism` too:
- `_CONTEXT_WORDS` only matches "human impact", not "human-machine".
- Only `application` and `context` questions are optional, so this one became **required**. The model's `human`
  perspective was overridden.

The agent asked the human question because the system prompt asks for questions "from multiple perspectives (evidence,
critical, practical, human)". It said so itself in decision 1. The planner has no notion of what a foundational
explanation needs (what it is, how it learns, its main types, its limits, where it is used). It only adds a definition
question and a mechanism question when the right kinds are missing.

**Reproduction.** `validate_plan("what is a Machine Learning ?", <the 4 questions of event 813>)` gives the 5 questions
of event 815.
**Fix.**
- Classify a question by everything it asks, so "definition and mechanism" counts as a definition.
- Detect overlap between questions (shared keywords and the same kind) before adding a question.
- Stop asking for every perspective on every topic.
- Give definition topics a plan shaped like the topic's domain (Phase 7 taxonomy).
**Regression tests.** The exact 4-question input must give no two overlapping questions, and the human-interaction
question must be optional.

## B. Discovery: off-topic results and reworded repeats

**Root causes.**
1. *Query construction* (`QueryPlanner.suggest`): queries are built as subject + the first other keyword of the
   question + a fixed suffix. That gave "machine learning defines survey" and "machine learning core survey". Words
   like "defines" and "core" are not search terms.
2. *Repeat detection* (`is_redundant`) compares exact word sets, per source, with Jaccard ≥ 0.8.
   - "machine learning major limitations" against "machine learning limitations failure modes" scores 0.5, so it counts
     as new.
   - The same query on another source is always new.
   - The agent therefore reworded one idea three times ("limitations failure modes", "major limitations",
     "limitations") and never changed the concept.
3. *Only one strategy*: every critical search is `<subject> limitations`. Nothing tries related concepts (overfitting,
   generalization, distribution shift, bias), other source types (textbooks, surveys) or the remaining providers.
   - When `suggest` has nothing left, the only fallback is a text hint: "use other terms".
4. *Screening*: 10 of 12 results were marked off-topic by the model screen.
   - **It cannot be proven whether relevant results were thrown away**: the event log records counts, not the
     rejected titles.
   - A plain "machine learning limitations" query on arXiv returns papers that each study one narrow limitation.
     Rejecting them as answers to a *general* question is defensible. Searching that way at all is not.

**Fix.**
- Track queries by concept, not by word set.
- Add a bounded list of strategies, each tried once: synonyms, sub-concepts of the domain, survey/textbook, another
  provider.
- Record why each strategy was chosen.
- Log the rejected titles and the reason for each.

**Regression tests.**
- The three reworded queries of this run count as one concept.
- After a 0-new-results search, the next suggestion uses a different concept or source type.

## C. Evidence evaluation: one claim answered four questions

**Root cause.** "A concise overview of machine learning—computer programs that learn from data—the basis of such
applications as voice recognition and driverless cars." (W3208674021#1, from a book blurb) was tagged
`answers: [0, 1, 2, 5]` by one `EvidenceJudge.review` call (`app/agent/discovery/judge.py`).
- *Topic relevance*, *question relevance*, *answer sufficiency* and *strength* are one integer list. Nothing separates
  them.
- The focused per-question check (`_focus`, added earlier) only re-checks questions that are still **open**. A
  question the review wrongly marked as answered is never checked again.
- Coverage counts any claim that is tagged, however many questions it is tagged with, so this claim alone covered 60%.
- It "answered" Q5 (human-machine interaction) although it says nothing about it.

**Fix.**
- Make the judge return, for each claim and question pair, separate relevance, sufficiency (full / partial / none) and
  directness values, with a reason.
- Count only a *sufficient, direct* answer toward coverage.
- When one claim is tagged with several questions, check each question again on its own.
- Strength and source quality stay rule-computed: source kind, independence group, and verbatim or not.

**Regression test.** Replay this claim against these 5 questions with a fake judge that tags all of them. Coverage
must not count Q5, and multi-question tags must trigger a per-question re-check.

## D. Adaptive discovery: no change of strategy

**Root cause.**
- The only adaptation is the text "The terms may be wrong: use the words an expert would use".
- `next_actions` keeps suggesting `<subject> limitations` on the next provider. The agent followed it, which is the
  behaviour the prompt asks for.
- The session records each search's outcome (`new_items`, `off_topic`), but nothing reads those outcomes to pick a
  different kind of search.
- Step 3 repeated an earlier query word for word. That is a model error, which the session caught. It still used an
  iteration.

**Fix.** Same as in B: an outcome-driven strategy selector inside `DiscoverySession` / `QueryPlanner`, with no new
agent. A failed concept is marked exhausted, and the next suggestion must differ in concept, source type or provider.

## E. Completion: from 60% to "saturated"

**Root cause.** `ResearchCompletionEvaluator` (`planning.py`, around line 294) sets
`status = "continue" if actions else "saturated"`.
- "Saturated" therefore means **the planner ran out of word recombinations** (or `_diminishing` fired). It does not
  mean the question cannot be answered.
- Q3 (limits of machine learning) is very well documented.
- The controller does not treat `saturated` as complete. `outcome.py` maps it to its own state, and the earlier tests
  check that a spent budget is never completion.
- But `benchmark.py` lists `saturated` as an **acceptable** final state for 8 of its 10 cases, including the
  definition cases. That lets "strategy exhausted" score as a pass.

**Fix.**
- Split saturation into `strategies_exhausted` (searches ran out) and `evidence_insufficient` (several different
  strategies ran and found nothing).
- Never accept either as a pass for a question the benchmark marks as answerable.

## F. Provider failure: HTTP 400 from Gemini

**Facts established.**
- The failing call was the ReAct engine's **8th decision request** (`ReActEngine.run`, `engine.py:106`). The step
  before it produced no `execution.stopped` or `completion_check` event, and no decision 8 was recorded.
- The request shape (model, `response_format: json_object`, `temperature`, `max_tokens = 8000`, system + user
  messages) is identical to decisions 1-7, which succeeded. Only the prompt text differs.
- **Replay.** I rebuilt the 8th prompt from the logged steps (the full observations are in the events): system 12,384
  characters, user 6,047. I sent it once with the same payload. Gemini answered **200 in 4.3 s** with a valid final
  decision. The request format is compatible with the endpoint.
- The 400 took **15 s** to arrive. A 400 for an invalid request comes back immediately. `_call_openai` retries
  429/5xx/408/409 for Gemini (`GEMINI_MIN_RETRIES`, backoff 3 s → 6 s → 8 s), so 15 s fits one or two throttled or
  failed attempts followed by the 400. **Retries are not logged, so this is unconfirmed.**

**Precise cause: not provable from the records.** `_call_openai` (`app/agent/llm.py`) calls `raise_for_status()`.
The `HTTPStatusError` text holds only the status line and URL, and the response body (Google's `error.message` /
`error.status`) is never read or logged. A matching replay succeeds. So the 400 was either transient on Google's side
or caused by a detail of the original prompt that the replay did not reproduce. The fix starts with capturing the body
so the next occurrence names its cause.

**Why the partial investigation was lost.**
- `HTTPStatusError` is not one of the errors `engine.py:113` catches (`ValidationError`, `ValueError`, `KeyError`). It
  is not wrapped in `LLMFailureError` either.
- So it escapes `ReActEngine.run` → `ResearchAgent.run`, and `_conclude` never runs.
- `investigations.py` writes no `discovery_report.json`, although the session held 2 sources, 3 verbatim claims and a
  computed status.
- `ResearchOutcome` already has a `provider_failure` stop cause and a `blocked` state, but the exception bypasses them.

**Reproduction (mocked, free).** Give `ReActEngine` an `LLMClient` whose transport returns 400 on the Nth decision.
The run raises and no report exists.

**Fix.**
- Classify provider errors in `_call_openai`: invalid request, auth, rate limit, server, timeout, empty, malformed.
  Use one `ProviderError` subclass of `LLMFailureError` carrying the category, the status, the provider's error
  message (with key and header values removed), the model and the latency.
- Log each retry.
- In `ReActEngine`, catch `LLMFailureError` from a decision, set `stop_reason = "provider_failure"` and return the
  state.
- `ResearchAgent` then builds the brief and the report from what exists, and the controller reports `blocked` /
  `provider_failure` with the gaps. The status is never `complete`.

**Regression tests.**
- 400 with a body: no retry, the body text appears in the error, the key does not.
- 429 and 503: bounded retries, then `ProviderError(rate_limit|server)`.
- Timeout, empty content, malformed JSON.
- A 400 at decision N keeps the partial report, with state `blocked` and stop cause `provider_failure`.

## What already exists (do not rebuild)

The working tree already holds the earlier upgrade (`docs/research/AgentOS-Research-Intelligence-Upgrade.md`):
- `ResearchPlan` and `validate_plan`
- answer types and per-type completion criteria
- the focused per-question check
- the synthesis with rule checks
- the rule-based auditor
- `ResearchController` with `stop_cause`
- the 10-case benchmark

The defects above are gaps in those components, not missing components. Phases 2-9 should extend them.

## Recommended order

1. F: error capture and classification, plus preserving partial results. Small, and it unblocks honest live testing.
2. C: separate the evaluation dimensions and stop one claim covering several questions. Coverage numbers are
   misleading until this is done.
3. A + Phase 7: overlap detection, whole-question classification and the domain taxonomy for planning.
4. B + D: concept-level query tracking and the bounded strategy selector.
5. E + Phase 8: split saturation and tighten the benchmark's acceptable states, then run the benchmark live on Gemini.

---

## Fixes and results (2026-12-21)

### What changed
| Problem | Fix | Where |
|---|---|---|
| A. Overlapping and unneeded questions | Questions are classified by everything they ask ("definition and mechanism" counts as a definition). Overlapping questions are dropped with a note. Human-interaction, adoption and trust questions are optional `context`. Main-types questions are a new optional `taxonomy` kind. Each question states its purpose. The prompt no longer asks for four perspectives. Domain taxonomy (10 AI domains) words the mechanism question. | `planning.py`, `domains.py`, `react/context.py` |
| B. Reworded repeats, invisible rejects | Concept keys ("limitations", "failure modes" and "major limitations" are one concept). A repeat on a source is skipped with its reason. Every rejected result is logged with title and reason (`rejected_results`). | `planning.py`, `session.py` |
| C. One claim answering four questions | A claim tagged with 2 or more questions is re-checked against each one on its own: answers, partial or rejected, with a reason. For yes/no topics, a claim about another product or setting is at most partial and cannot answer or contest the topic. Each claim carries `assessments` and a rule-based `strength`. Partial-only questions are `partially_answered`. | `judge.py`, `session.py`, `outcome.py` |
| D. No change of strategy | A bounded strategy list per question: direct, then source type (encyclopedia, textbook, survey or review), then domain sub-concepts (overfitting, distribution shift ...), then synonyms. A concept with nothing new on two searches is exhausted. Each suggestion names its strategy and reason. | `planning.py` |
| E. Saturated read as finished | `saturation_reason`: `strategies_exhausted`, `evidence_insufficient` (only after 3 or more different concepts on 2 or more sources), `budget_exhausted` and others. Only `evidence_insufficient` becomes state `insufficient_evidence`. The benchmark no longer accepts `saturated` for answerable questions. | `planning.py`, `outcome.py`, `benchmark.py` |
| F. Gemini 400 lost the run | `ProviderError` with a category (invalid_request, authentication, rate_limit, quota_exhausted, server, timeout, network, empty_response, malformed_response), the provider's own message (redacted), status, latency and attempts. Only retryable categories are retried, within a bound, and each retry is logged. The engine stops with `provider_failure` and keeps its state, also when the failure happens while judging after the loop. The run is reported as `model_failure`, never `complete`, and the error is stored on the run. | `llm.py`, `react/engine.py`, `research_agent.py`, `investigations.py` |

New sources (registered in `default_registry`):
- `wikipedia`: MediaWiki action API, lead sections.
- `mediawiki`: any MediaWiki `api.php` (`MEDIAWIKI_API_URL`, default Wikibooks).
- `huggingface`: Hugging Face Papers; they merge with arXiv by ID.
- `huggingface_models`: the Hub; context only.

Wiki pages are `reference_work`: a secondary source. All pages of one wiki count as one team. Their opening sentences become background claims, labelled "a reference work describes ..." in the synthesis.

### Tests
- Python: 368 passed, of which 42 are new in `tests/test_research_reliability.py`. All are mocked: no network or quota.
- Frontend: 25 passed. The production build is clean.

Intentional test changes:
- the source count is now 10;
- the daily-quota test expects a classified `ProviderError`;
- the benchmark has 17 cases;
- low novelty now retires a concept instead of ending the search;
- one fake judge answers the new topic check.

### Live benchmark (Gemini `gemini-3.5-flash-lite`, free tier, `output/benchmark/`)
| Case | State | Pass | Time | Tool calls |
|---|---|---|---|---|
| What is machine learning? | complete | yes | 25 s | 2 |
| What is overfitting? | complete | yes | 68 s | 2 |
| What are the limitations of current AI agents? | complete | yes | 223 s | 8 |
| Does whale song improve sourdough rising? | insufficient_evidence | yes | 201 s | 8 |
| Why can AI models hallucinate? | partially_complete (model_failure, 503) | yes | 353 s | 8 |

Before: the machine-learning run of 14:50 failed after 3 min 7 s and saved no report.

During the first live attempts Gemini answered 503 "high demand" repeatedly, and once DNS failed:
- two cases failed before any evidence existed, and the error named the cause;
- two kept their partial evidence as `model_failure`.

The whale-song case first came out **contested**, because beer and biogas sound studies were counted as answering the topic. That led to the topic check in C. The rerun gives `insufficient_evidence`.

Each live run draws different sources: these are single samples, not averages.

### Remaining limitations
- The free Gemini tier is often overloaded (503), and runs take 1-6 minutes. Two of seven attempts could not finish.
- The model judge is still the weakest link. The confirmation checks reduce its errors but depend on it.
- A definition answered only by Wikipedia can reach `complete`: the rules let one authoritative source define a term. The audit warns that all evidence is secondary.
- The planner's own query wording can be clumsy ("listening whale song improve limitations").
- Token usage is still not recorded, and full text is never read.
