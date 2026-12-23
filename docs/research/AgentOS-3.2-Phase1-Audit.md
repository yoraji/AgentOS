# AgentOS 3.2: Phase One audit of the ResearchAgent

**Date:** 20 December 2026. **Scope:** read-only investigation; no code was changed.
**Read:** `research_agent.py`, `discovery/` (models, analysis, judge, planning, session, sources), `react/` (engine, stop, executor), `evidence_graph.py` (`evidence_confidence`), `reference_sources.py` (extraction, brief builder), `schemas.py` (brief and evidence models), the orchestrator, ScriptAgent and QualityAgent integration, `tests/test_discovery.py`, and real runs in `output/`.
**Baseline:** `pytest -q`: 270 passed, 9 subtests passed (198.6 s).

---

## 1. Summary

The 3.1 ResearchAgent is already much closer to "uncertainty-driven" than a search loop:

- Research questions with perspectives.
- Completion criteria that ignore document count.
- Judged relevance and claim-to-question mapping.
- Independence grouping by author.
- Contradiction detection, including stance-derived contradictions.
- Retraction checks.
- Per-source timeouts, cooldowns and a search cache.
- A hard search budget.
- A `final_check` that can push back on a premature finish.

The main weaknesses are not in discovery. They are in **what survives into the brief** and **who has the last word on completion**:

1. **The model, not the controller, has the last word on completion.** After two rejections the engine accepts the model's finish anyway (`final_answer_with_open_gaps`).
2. **"Saturated" and "complete" look the same downstream.** `final_check` returns no objection for both, and `stop_reason` is `final_answer` in both cases.
3. **The brief throws away the uncertainty it computed.** It carries no list of unanswered questions or gaps. Claims lose their question mapping, verification status and finding-or-background type when converted to `VerifiedClaim`.
4. **Evidence is abstract-only.** It is selected by wording patterns, with at most 3 findings and 3 limitations per paper, and has no scope, population, conditions or method.
5. **Independence is judged only by shared author names.** Shared datasets, citations, and review-versus-primary-study are not considered.
6. **Synthesis is binary.** Claims either "support" or "contradict" each other. There is no partial agreement, no different-conditions case, and no explanation of why sources disagree.
7. **Three ways to build a brief** (arXiv, single-source OpenAlex, discovery) and **two claim extractors** survive from earlier versions.

Most of the 3.2 spec can be met by **extending existing models and moving decisions into deterministic code**, not by adding a parallel system.

---

## 2. Current components and responsibilities

| Component | File | Responsibility |
|---|---|---|
| `ResearchAgent` | `research_agent.py` | Registers 9 tools, runs the ReAct engine, picks one of 3 brief builders, returns `ResearchResponse`. |
| `ReActEngine` | `react/engine.py` | Thought, action, observation loop. Model or offline policy decides. Calls `final_check` on finish and rejects at most 2 times in a row. |
| `StopController` | `react/stop.py` | 1-10 tool calls, wall clock (240 s for research), same action 3 times in a row. |
| `ToolExecutor` | `react/executor.py` | Validates arguments, applies a timeout, turns errors into observations. Re-raises `LLMFailureError`. |
| `DiscoveryToolkit` | `discovery/session.py` | Tools `discover` and `extract_evidence`, plus `final_check` and `build_brief`. |
| `DiscoverySession` | `discovery/session.py` | Run state: pool, assessments, aliases, claims, answers, stance, relations, search records. |
| `QueryPlanner` | `discovery/planning.py` | Default questions, plus suggested next searches per open question (source order by pillar). |
| `ResearchCompletionEvaluator` | `discovery/planning.py` | 5 criteria, and the status `complete`, `saturated` or `continue`, plus gaps and next actions. |
| `EvidenceJudge` | `discovery/judge.py` | 2 model calls: `screen` (direct, partial or off, plus questions) and `review` (stance, answers, relations). |
| `analysis.py` | `discovery/analysis.py` | Deduplication, merging, independence groups, quality score, regex method detection, conflict hint. |
| Sources | `discovery/sources.py` | 6 adapters, registry with cooldowns, cache, concurrent executor, Crossref retraction check. |
| Extraction | `reference_sources.py` | `extract_reference_claims`: regex `FINDING_PATTERN`, `LIMITATION_MARKERS`, at most 3 of each. |
| `evidence_confidence` | `evidence_graph.py` | Additive score with caps (one source 0.55, unconfirmed 0.64, contested 0.60, judged by wording 0.60). |
| Brief / graph models | `schemas.py` | `ResearchBrief` (at most 5 sources, 8 claims, 5 limitations), `VerifiedClaim`, `EvidenceNode`/`Edge`. |

## 3. Data flow

```text
task
 └─ ReActEngine ── model decision (1 LLM call per step)
      ├─ discover(questions, searches)
      │    QueryPlanner redundancy check -> DiscoveryExecutor (parallel, 15 s per search / 35 s total)
      │    -> normalise -> retraction check (Crossref) ‖ EvidenceJudge.screen (1 LLM call)
      │    -> session.add (dedupe/merge, relevance >= 0.45) -> evaluator.evaluate -> RESEARCH STATUS
      ├─ extract_evidence(ids)
      │    extract_reference_claims (regex, abstract only) -> EvidenceJudge.review (1 LLM call)
      │    -> answers / stance / relations -> evaluator.evaluate -> RESEARCH STATUS
      └─ final -> final_check -> evaluator: "continue" means reject (max 2), else accept
 └─ build_brief: claims that answer something -> build_reference_brief -> EvidenceGraph
      + context nodes + corroborates/contradicts edges + evidence_confidence
 └─ ResearchResponse(brief, stop_reason, trace, discovery report)
      -> AudienceIntelligence -> ScriptAgent (reads brief only) -> QualityAgent (graph from brief)
```

The `DiscoveryReport`, which holds the gaps, completion status and question coverage, is saved to disk and shown in the UI. **No downstream agent reads it.**

---

## 4. Weaknesses

Each weakness is given as **Problem → Root cause → Proposed solution → Expected benefit → Verification**.

### W1. The model can override the completion decision (critical)
- **Problem:** after `MAX_FINAL_REJECTIONS = 2`, the engine accepts the model's finish even though the evaluator says `continue`. In the real run `20261219-161223-…hallucin`, steps 3-5 were three `final` attempts. The brief was then built with Q2 and Q3 unanswered and only 1 independent source.
- **Root cause:** `ReActEngine` treats the objection as advice. The limit exists to prevent loops, but the result is labelled as a finish.
- **Solution:** a deterministic `ResearchController` owns the research state. The model may *propose* completion, and the controller *authorises* it. When the model insists, the run ends with the controller's state (`partially_complete`, `insufficient_evidence`, `contested` or `saturated`), never `complete`. The loop protection stays.
- **Benefit:** completion means the criteria actually hold.
- **Verification:** spec Test 7. A scripted model says `final` every step while questions are open. Expected: the state is not `complete`, unanswered questions appear in the brief, and confidence is capped.

### W2. "Saturated" is indistinguishable from "complete" (high)
- **Problem:** `final_check` returns `None` (accept) for `saturated` as well as `complete`. Both produce `stop_reason="final_answer"`. Budget exhaustion with open gaps (`max_iterations_reached`) is not a research state at all.
- **Root cause:** a three-value status (`complete`/`saturated`/`continue`) is mixed up with the engine's stop reasons.
- **Solution:** explicit `ResearchState` values: `planning`, `investigating`, `partially_complete`, `complete`, `insufficient_evidence`, `contested`, `saturated`, `blocked`. Store the value on the brief.
- **Benefit:** the orchestrator, UI and ScriptAgent can tell "done" from "gave up".
- **Verification:** unit tests for each transition, and the orchestrator test that `state` reaches `orchestrator_result.json`.

### W3. The brief drops the uncertainty (high)
- **Problem:** `ResearchBrief` has no field for unanswered questions or gaps. `VerifiedClaim` has only `claim`, `source_url`, `evidence` and `kind`. The `answers` list added in `build_brief` is silently discarded by Pydantic (confirmed in the saved `research_brief.json`). Claim verification status (`corroborated`/`contested`/`single_source`) exists only inside the graph.
- **Root cause:** `ResearchBrief` predates discovery, and was kept for compatibility.
- **Solution:** add optional fields, so that old briefs still load:
  - On `ResearchBrief`: `research_state`, `questions` (with status), `open_questions`, `contradictions`.
  - On `VerifiedClaim`: `claim_id`, `answers`, `verification`, `statement_type`, `scope`.

  The ScriptAgent prompt should forbid stating answers to open questions.
- **Benefit:** downstream agents see exactly what is known and what is not.
- **Verification:** a schema round-trip test, a test that a script sentence answering an open question fails QualityAgent, and a golden-file test on a saved brief.

### W4. Abstract-only, pattern-selected evidence with no scope (high)
- **Problem:** `extract_reference_claims` keeps at most 3 sentences that match `FINDING_PATTERN`. It has no method, population, conditions or outcome. "Background" sentences can become claims when no finding matches. A narrow lab finding can become a universal script line, as with "It always bluffs." The QualityAgent caught that one only by luck of phrasing.
- **Root cause:** extraction is regex over abstracts, and claims have no scope model.
- **Solution:** staged acquisition.
  - **Stage A** stays as it is: abstract, verbatim.
  - **Stage B:** a legal open-access full text (OpenAlex `open_access.oa_url`, arXiv PDF/HTML, PMC), fetched only when a question remains open and the abstract lacks method or limits. Every passage keeps its location (section, character offset).
  - Add a `ClaimScope` model (`population`, `conditions`, `outcome`, `not_generalizable`, `uncertain`). Scope is filled by one model call per paper, and only from quoted text. An empty field means "not stated", never guessed.
  - Mark full text that could not be fetched as `fulltext_unavailable`.
- **Benefit:** fewer overgeneralised scripts, plus real methodology and limitation extraction.
- **Verification:** fixtures with known abstract and full-text pairs. Assert that every scope field is a substring of the source or empty, and that limitations increase.

### W5. Independence is judged only by author names (medium)
- **Problem:** `independent_groups` merges papers that share an author name. A review and the primary studies it summarises count as independent. Two papers on the same dataset count as independent. Namesakes collapse unrelated teams.
- **Root cause:** only author names are available in `DiscoveredItem`.
- **Solution:**
  - Add `is_review` (from methodology detection) and `references` / `related_works` IDs. OpenAlex returns `referenced_works` at no extra cost, and Semantic Scholar returns references.
  - Dependence edges: `shared_author`, `cites`, `review_of`, `same_dataset` (only when a dataset name is quoted in both).
  - Record *why* two sources are dependent.
- **Benefit:** "two confirmations" means two independent teams.
- **Verification:** unit fixtures for review-of-primary, citation, shared-dataset and namesake-with-ORCID cases.

### W6. Synthesis is binary and unexplained (medium)
- **Problem:** relations are only `supports` or `contradicts`, with one `point` sentence. There is nothing for partial agreement, different conditions, or methodological disagreement. Stance-derived contradictions use a generic point ("Opposite results on the topic").
- **Root cause:** a single `EvidenceReview` prompt, with no scope data to compare.
- **Solution:**
  - Extend `ClaimRelation.relation` with `partially_supports` and `differs_by_conditions`.
  - Add `reason` (`population`, `method`, `measure`, `conditions`, `unknown`), filled only when the scopes of both claims state it.
  - Add an `EvidenceSynthesis` object per research question: agreement, disagreement, likely reasons, and the claim IDs behind each.
  - No majority vote: the confidence caps stay.
- **Benefit:** it can explain why sources disagree, not just report that they do.
- **Verification:** spec Test 6, with fixture papers giving opposite findings under different populations. Expected: both are kept, the relation is `differs_by_conditions` with reason `population`, and the state is `contested`.

### W7. A confidence number appears even when nothing was evaluated (medium)
- **Problem:** `evidence_confidence` returns 0.2 when nothing answers the topic. The old saved run shows `verification_accuracy=1.0` with 0 statements checked. Current code fixed that metric, but not the general pattern.
- **Root cause:** floats are used where "not evaluated" is the honest value.
- **Solution:** `confidence: float | None` plus `confidence_state` (`evaluated` / `not_evaluated` / `insufficient_evidence`). Do the same for discovery-report metrics such as `provenance_rate`, which currently defaults to 1.0 when nothing was quoted.
- **Benefit:** a perfect score can never come from missing data.
- **Verification:** tests for an empty run and for a run with no claims.

### W8. Duplicate responsibilities left over from earlier versions (medium)
- **Problem:**
  - Three brief builders: `build_brief_from_state` (arXiv), `build_reference_brief` (OpenAlex), and `DiscoveryToolkit.build_brief`, which wraps the second.
  - Two extractors (`_extract_from_abstract`, `extract_reference_claims`).
  - Three relevance measures (`is_on_topic`, `_relevance`, judge fit).
  - Nine tools exposed to the model, including `assess_relevance`, which measures audience appeal despite its name.
- **Root cause:** discovery was added beside the single-source path instead of replacing it.
- **Solution:**
  - With a model, expose only `discover` and `extract_evidence` (plus a new `acquire_fulltext`).
  - Keep the single-source tools only for `ResearchOfflinePolicy` (tests).
  - Route every brief through `build_brief`.
  - One extractor.
- **Benefit:** a smaller prompt, fewer wrong tool choices, and one code path to test.
- **Verification:** the existing tests still pass, and there is a test that the model-facing registry lists only the research tools.

### W9. No independent audit of the final brief (medium)
- **Problem:** nothing re-reads the finished brief for overstatement, missing perspectives or unjustified confidence. QualityAgent checks the *script*, not the research.
- **Solution:** a `ResearchAuditor`.
  - Deterministic checks first: every claim is quoted verbatim; scopes are substrings; confidence is consistent with the caps; open questions are listed; context sources support nothing.
  - Then one optional model call that may only *flag* claim IDs, never add evidence.
  - Findings go to the controller, which can block (`blocked`) or downgrade the state.
- **Benefit:** a second line of defence before the script is written.
- **Verification:** seeded faulty briefs (an overstated claim, a hidden contradiction, an inflated confidence). The auditor flags each, and on a clean brief it flags nothing.

### W10. Only 4 perspectives, and the questions lack structure (low)
- **Problem:** `Perspective` covers `evidence`, `critical`, `practical` and `human`. The spec adds `methodological` and `historical`. Questions have no ID, objective, expected evidence type, importance, dependencies or status.
- **Solution:** extend `ResearchQuestion` with optional fields and stable IDs (`Q1`...). Status is computed by the controller, not stated by the model.
- **Verification:** model validation tests, plus the planner suggesting sources for the new perspectives.

### W11. No research-quality benchmark (medium)
- **Problem:** `--eval-iterations` compares budgets on graph counts only. There are no domain fixtures for the spec's Tests 1-4, and no old-versus-new comparison.
- **Solution:**
  - Recorded fixtures: saved provider responses for the spec's 4 questions, replayed through the cache layer, so they are deterministic and free.
  - A metrics module: question coverage, traceability (passage found in source), independence, contradiction recall on seeded pairs, method and limitation extraction, calibration buckets, latency, LLM calls and tokens. Missing metrics are reported as `not_evaluated`.
  - A live mode that runs the same 4 questions on Gemini with an equal budget for the old and new agent.
- **Verification:** the benchmark report itself, versioned in `docs/research/`.

### W12. Token and cost accounting is missing (low)
- **Problem:** there is no count of LLM calls or tokens per run. On the free Gemini tier, quota is the real limit.
- **Solution:** `LLMClient` records the number of calls and the usage metadata returned by the provider. The `DiscoveryReport` gets `llm_calls` and `tokens`, with a configurable per-run token budget that the controller treats as a stop condition (`saturated`, not `complete`).
- **Verification:** mocked-provider tests that check the counts.

---

## 5. What already works and should be kept

- **Quantity is not completeness:** tested by `test_quantity_is_not_completeness`.
- **The model cannot inject claims through `final`:** `test_model_cannot_inject_claims_through_the_final_answer`.
- **Context sources never support a statement:** `test_ai_fact_checker_never_sees_context_nodes`.
- **Provider failures:** partial results are kept, cooldowns apply, and a total outage is a named error. This covers spec Test 5.
- **Opposite results become a contradiction**, even when the model fails to list the pair. This partly covers spec Test 6.
- **Confidence caps by weakest link:** `test_confidence_is_capped_by_the_weakest_link`.
- **A judge failure stops the run** when fallback is off.

## 6. Performance notes

- The model calls per run are: 1 per ReAct step, 1 per `discover` with new records, and 1 per `extract_evidence`. `review` is cached when no new claims arrived. This is reasonable. The biggest saving is W8: a smaller tool list means shorter prompts.
- `session.known()` is a linear scan and `independent_groups` is O(n²). With at most about 70 records per run, this is negligible and should not be optimised yet.
- Observations are capped at 9000 characters. Only the newest RESEARCH STATUS is kept in the prompt, which is good.

## 7. Proposed target architecture (no new agent, no parallel path)

```text
ReActEngine (unchanged loop)  ── final? ──►  ResearchController.authorise(state)   [new, deterministic]
   tools: discover | extract_evidence | acquire_fulltext [new]
          │                    │                │
     DiscoverySession  (extended: question status, scopes, dependence edges, token use)
          │
     EvidenceJudge (extended prompts: scope, relation reasons)  ── model only for meaning
          │
     EvidenceSynthesis per question [new, deterministic over judged relations]
          │
     build_brief  ──►  ResearchAuditor [new: deterministic checks + optional flag-only model call]
          │
     ResearchBrief (backward-compatible optional fields)
        ├─ scientific view: questions + status, claims + scope + verification, contradictions, open questions
        └─ communication view: discoveries, misconceptions, examples, simplification limits (references claim IDs only)
```

## 8. Required schema changes (all additive and optional)

| Model | New fields |
|---|---|
| `ResearchQuestion` | `id`, `objective`, `expected_evidence`, `importance`, `depends_on`, `status`. `perspective` adds `methodological` and `historical`. |
| `VerifiedClaim` | `claim_id`, `source_id`, `answers`, `statement_type` (`finding` / `author_interpretation` / `background`), `scope: ClaimScope`, `verification`, `location` |
| `ClaimScope` (new) | `population`, `conditions`, `outcome`, `evidence_type`, `not_generalizable`, `uncertain` |
| `ClaimRelation` | relation types `partially_supports` and `differs_by_conditions`, plus `reason` |
| `ResearchBrief` | `research_state`, `questions`, `open_questions`, `synthesis`, `communication`, `confidence_state`, `audit` |
| `DiscoveryReport` | `llm_calls`, `tokens`, `fulltext_attempts`, `dependence_edges`; metrics `float \| None` |

`ResearchBrief`'s limits (5 sources, 8 claims, 5 limitations) stay for the script view. The full scientific view goes in `evidence_graph` and the new fields.

## 9. Recommended implementation order

Each step is one reviewable change with its own tests, in the order of the spec's section 11:

1. **Controller and states** (W1, W2, W7): highest value, small change, fixes the real incident.
2. **Brief carries the uncertainty** (W3) and the ScriptAgent and QualityAgent use it.
3. **Question model and new perspectives** (W10).
4. **Consolidate tools and brief builders** (W8).
5. **Claim scope and staged full-text acquisition** (W4).
6. **Independence edges** (W5).
7. **Synthesis** (W6).
8. **Research auditor** (W9).
9. **Token accounting** (W12).
10. **Benchmark fixtures, metrics and old-versus-new report** (W11). The fixtures for Tests 1-4 should be recorded early, after step 1, so every later step is measured.

## 10. Risks and trade-offs

- **Free-tier quota.** Scope extraction and auditing add model calls. To limit this, batch scope extraction with the existing `review` call where possible, keep deterministic checks first, and make the auditor's model call optional.
- **Full-text legality and size.** Use only open-access URLs that the index declares. Cap the downloaded size and the time spent. Never scrape paywalled pages.
- **Schema growth.** All new fields are optional, so the API, the UI and saved runs keep working.
- **Stricter completion means more runs end `partially_complete`.** That is the honest result. The orchestrator will still write a script, but with the qualifier rules the low-confidence path already uses. It will not block more runs unless the user wants that.
