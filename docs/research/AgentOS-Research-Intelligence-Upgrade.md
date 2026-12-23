# AgentOS — Research Intelligence Upgrade: results

Date: 2026-12-21. Model for every live run: Gemini (`gemini-3.5-flash-lite`, free tier). All live runs were made
through the Research Studio API and are stored under `output/<run_id>/`.

**Summary.** The ResearchAgent now has a rule-checked plan, per-answer-type completion criteria, a synthesis whose every
sentence is checked against the cited claims, an independent rule-based auditor, and a controller that alone decides
the final research state and states why research stopped. Live runs exposed six further defects during the work; all
six are fixed and covered by regression tests. Two problems remain that rules cannot fix: the model judge often
misses claims that answer narrow questions, and searches for "What is an LLM?" rarely return foundational sources.

---

## 1. Initial architecture audit

The Phase One audit (`docs/research/AgentOS-3.2-Phase1-Audit.md`, weaknesses W1-W12) still describes the starting
point. The production path is: `ResearchAgent.run` → `ReActEngine` → tools `discover` / `extract_evidence`
(`app/agent/discovery/session.py`) → `final_check` → `DiscoveryToolkit.build_brief` → `ResearchBrief` +
`DiscoveryReport` → ScriptAgent. Older single-source tools (`search_arxiv`, `search_references`) are still
registered and feed the same session.

## 2. Root causes of the observed failures

| Failure seen live | Root cause | Fixed by |
|---|---|---|
| Q2/Q3 empty although relevant papers were read (hallucination run, before) | One review judged every claim against every question at once; narrow questions lost | Focused per-question check (`_focus`, `EvidenceJudge.answering`). Partly fixed: see §9 |
| Confidence 0.89 with 33% question coverage | `evidence_confidence` only *mentioned* coverage | Coverage caps: <50% → 0.60, <100% → 0.75 |
| "Complete" was possible after a model-insisted finish or a spent budget | The model's finish and the evaluator were the authority | `ResearchController` + `stop_cause` |
| Executive summary = the first source's abstract | No synthesis existed | `synthesis.py` |
| "What is an LLM?" needed two independent teams like an empirical claim | One set of criteria for every question | `answer_type` + `REQUIRED_CRITERIA` |
| Author lists and proceedings headers became "claims" | Sentence picker had no notion of a statement | `is_statement` |
| *Found during this work:* 8 of 9 synthesis sentences wrongly rejected | Model echoed label tags (`Q1`), read as invented numbers | Tags stripped; listing format changed |
| *Found:* "What is an LLM?" marked **contested** | for/against stance pairs used for a definition | Stance conflicts only for yes/no questions |
| *Found:* surveys treated as primary studies | Review detection only matched "this review" | Title-level survey/review detection |
| *Found:* 100% coverage while a question had no evidence | Coverage counted required questions only; model's "practical" label made a limitations question optional | Coverage over all questions; question kind decided by its words |
| *Found:* a mechanism question classed as a definition | "What are the …" matched the definition rule | Ordered classification rules |
| *Found:* "What is an LLM?" answered with hallucination sentences and passed as complete | Audit checked citations, not whether the answer defines the subject | Definition audit rule + definition-first claim order |

## 3. Architecture changes (no new agent, no parallel path)

```
discover(questions) ─► validate_plan ─► ResearchPlan (answer type, required questions, required criteria)
extract_evidence ─► EvidenceJudge.review ─► focused check per open question
final_check ─► ResearchCompletionEvaluator (criteria for this answer type)
build_brief ─► DiscoveryReport
ResearchAgent._conclude:
    question_outcomes ─► synthesize (model wording, rule-checked) ─► audit_research (rules only)
    ─► ResearchController.decide ─► state + stop_cause    (stored in discovery_report.json)
```

The LLM proposes the questions, the actions and the synthesis wording. Rules decide the answer type, which questions
and criteria are required, which synthesis sentences survive, the audit result and the final state.

## 4. Files

New:
- `app/agent/discovery/synthesis.py`: the synthesis and its sentence checks
- `app/agent/discovery/audit.py`: the independent auditor
- `app/agent/discovery/benchmark.py`: 10 benchmark cases, the rule-based scorer and a live runner
- `tests/test_research_intelligence.py` (40 tests)
- `tests/test_research_benchmark.py` (6 tests)

Changed:
- `app/agent/discovery/models.py`
- `planning.py`
- `session.py`
- `judge.py`
- `outcome.py`
- `app/agent/research_agent.py`
- `app/agent/evidence_graph.py` (the confidence caps)
- `app/agent/reference_sources.py` (`is_statement`)
- `app/control_center/investigations.py` (the 14-section report, Markdown export, metrics)
- Frontend: `types/research.ts`, `components/studio/Sections.tsx`, `components/studio/Monitor.tsx`, `styles/studio.css`
- Tests: `tests/test_discovery.py` (focused-check test; fake judges count by schema) and `tests/test_research_studio.py` (time-based wait)

## 5. Schemas (all additive; old runs still load)

- `ResearchQuestion`: `kind`, `required`, `added_by`
- New `ResearchPlan`: `answer_type`, `concepts`, `questions`, `required_criteria`, `notes`
- `CompletionReport`: `required_criteria`, `answer_type`
- `SourceRecord`: `access` (`abstract_only` / `metadata_only` / `full_text`), `primary_or_secondary`, `extracted_claim_ids`
- `ClaimRecord.verification`: `independently_corroborated`, `single_source_support`, `contested`, `unverified` or
  `not_evaluated`
  - The old names (`corroborated`, `single_source`) are mapped on load.
  - New fields `supporting` and `opposing`.
- `RelationRecord`: `shared_origin`
- `DiscoveryReport`: `plan`, `synthesis`, `audit`, `decision`
- `ResearchOutcome`: `stop_cause`, one of `criteria_met`, `diminishing_returns`, `agent_insisted`, `iteration_budget`,
  `time_budget`, `provider_failure`, `repeated_actions`, `cancelled` or `unknown`. Also `audit_status`.
- `ResearchState`: adds `failed`

## 6. Test results

- Python: the full suite passes, including 46 new tests (40 in test_research_intelligence.py and 6 in test_research_benchmark.py).
- Frontend: 25 Vitest tests passed; `npm run build` was clean.
- One test (`test_restart_indexes_investigations_from_their_manifest`) failed once under load and passed in 11 further
  runs. Its wait now has a 30-second deadline instead of 300 polls (about 6 s). A stuck run still fails it.

## 7. Before and after (live, same question)

"Why do large language models hallucinate instead of admitting uncertainty?" (same objectives, budget 8):

| | Before (old code) | After |
|---|---|---|
| Research state | partially_complete | partially_complete |
| Why it stopped | not recorded | `iteration_budget`: "A spent budget is not a finished investigation." |
| Question coverage reported | 33% | 100% at run time, which was the coverage bug in §2; 67% with the fixed formula (Q3 has no evidence) |
| Independent teams on the topic | 4 | 1 |
| Confidence | **0.89** | 0.55 |
| Synthesis | none (abstract quoted) | 3 direct-answer sentences, all citing claims, 0 rejected |
| Audit | none | passed with warnings (abstract-only; 24 of 28 claims answer nothing) |

The drop from 4 independent teams to 1 is correct, not a regression. The "after" run's topic claims come from the
arXiv preprint and the Nature version of one team's paper (Kalai et al.), and the independence check correctly treats
them as one team. Each live run draws different sources, so the comparison is one sample, not a benchmark.

## 8. Performance (live runs)

- Each investigation took 115–125 s, inside the 240 s limit.
- Every search was answered (search success 100%).
- One discovery step took 64 s while its searches took about 2 s each. The model call that screens results is the
  likely cause, possibly free-tier throttling. This was not confirmed.
- Token use is **not evaluated**: `LLMClient` does not record usage.

## 9. Known limitations

1. **The judge is the bottleneck.** In the "after" hallucination run, claims such as *"Unelicited verbal uncertainty
   did not track this risk: 75.3% of wrong answers carried no hedge"* plainly bear on "limits of uncertainty
   methods". The focused check still said no. Rules cannot fix the model's judgement; a stronger model (Claude) or
   human labels are needed to measure and improve it.
2. **Foundational sources are rarely found** for "What is an LLM?". Searches return specialised papers (RetNet,
   hallucination). Definition searches now add "survey", and the audit blocks a definition that is not defined, but
   retrieval itself is still weak.
3. **Abstract only.** Full text is never fetched, so scope, methods and limitations come from abstracts, and every
   report says so. Staged full-text retrieval (spec §4) is **not implemented**.
4. Independence is checked by shared authors only. Shared datasets, citations and underlying studies are not detected.
   The preprint-vs-published case is caught through the authors.
5. Relations are limited to supports and contradicts. "Qualifies" and "derived from" are not detected and never shown.
6. Semantic quality of a synthesis (is it a good explanation?) is not scored. The benchmark says so instead of
   inventing a number.
7. Phase 9 is not done: the ScriptAgent still receives the brief's claims, not the checked synthesis.
8. Sentence typing in the script fact check (framing vs empirical vs call-to-action) is not done.

## 10. Remaining technical debt

- `opposing_results` and the model's relation list are two sources of contradiction. They should become one.
- The benchmark runs only 2 of its 10 cases live (`llm`, and `hallucination` as an ad-hoc case). Run all of them with
  `.venv-win\Scripts\python.exe -m app.agent.discovery.benchmark --all`. That costs about 8 investigations of quota.
- The old single-source tools (`search_arxiv`, `search_references`) are still registered.

## 11. Example report: "What is an LLM?" (run `20261221-074446-investigation-what-is-an-llm`)

**Plan.** Answer type `definition`; required criteria `topic_answered`, `questions_covered`.
- The rule added "How does llm work, and how is it built or trained?" because the agent's plan never asked it.

**Questions and their status:**
- Q1 (definition and architecture): partially answered, by 1 source.
- Q2 (how it works and is trained; added by rule): partially answered, by 1 source.
- Q3 (failure modes and limitations): answered, by 3 independent teams.
- Q4 (practical use): optional, unanswered.

**Sources.**
- 7 found, 5 read, 1 unusable.
- A survey of hallucination mitigation was recognised as a secondary source.
- **No general LLM survey was found.**

**Claims.**
- 10 claims, all quoted word for word.
- 2 are independently confirmed. Their shared point: LLMs generate convincing but ungrounded content.

**Synthesis (written by the model, checked by rule, 0 rejected).** The direct answer was about hallucination, not a
definition.

**Decision.** At run time: `complete` (criteria met; audit passed with warnings).
- **This was wrong.** It led to the definition audit rule.
- Re-auditing the saved run with the final code gives **`failed`**: "The direct answer does not define the subject:
  none of its claims answers the definition question."
- The required action is "Find a foundational source (a survey or review) that defines the subject."
- With that audit, the controller's state is `partially_complete`.

The earlier run `20261221-073306` did find "Large Language Models: A Survey". Its direct answer was correct: *"One study
reports that a Large Language Model acquires general-purpose language understanding and generation abilities by
training billions of parameters on massive amounts of text data"* [W4391766565#2, reported]. It also rested on a
single source, which the report states.

## 12. Evidence traceability (from the run above)

Each synthesis sentence carries claim labels, for example:
- *"As models write human-like text, a key challenge remains around their tendency to generate ungrounded, convincing,
  but incorrect or misleading information."* [W4390602555#1, W7230749425#2], marked **established**.

Each label resolves to:
- a claim with its exact passage (verbatim: true; location: abstract),
- its source (title, DOI or URL, independence group, `abstract_only`),
- and its relations: `supports` between the two labels, counted, `shared_origin: false`.

The Research Studio's Evidence Explorer and Graph show the same chain.

## 13. Proof that incomplete research cannot become complete

Deterministic tests, all passing:
- `test_a_spent_budget_is_never_completion`: iteration budget, time budget, an insisted finish or a cancel, with
  failing criteria, gives `partially_complete`, with the cause stated.
- `test_complete_needs_required_criteria_and_a_passing_audit`: a failed audit turns `complete` into
  `partially_complete`.
- `test_provider_failure_blocks_research`: the run is `blocked`, not complete.
- `test_a_definition_answered_with_a_related_topic_fails_the_audit` (from the live failure above).
- `test_audit_rejects_confidence_stronger_than_the_coverage`, `test_audit_rejects_a_confirmation_from_the_same_team`
  and `test_audit_requires_contradictions_in_the_synthesis`.
- `test_complete_without_an_audit_fails_the_case`: the benchmark rejects "complete" without an audit.
- Live: the hallucination rerun stopped on its budget with criteria failing. It was reported as `partially_complete` /
  `iteration_budget`, with "A spent budget is not a finished investigation".
