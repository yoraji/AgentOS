// Research Studio contracts. They mirror app/control_center/investigations.py and app/agent/discovery/models.py.
// A value the backend never measured is null and must be shown as "Not evaluated", never as zero.

export type ResearchState =
  | 'planning'
  | 'investigating'
  | 'partially_complete'
  | 'complete'
  | 'insufficient_evidence'
  | 'contested'
  | 'saturated'
  // Infrastructure stopped the run (model or search provider unavailable); not a verdict on the evidence.
  | 'pending_evaluation'
  | 'pending_research'
  | 'blocked'
  | 'failed';

export type QuestionStatus = 'unanswered' | 'partially_answered' | 'answered' | 'contested' | 'insufficient_evidence';

export interface InvestigationSummary {
  run_id: string;
  subject: string;
  objectives: string | null;
  status: string;
  research_state: ResearchState | null;
  created_at: string;
  completed_at: string | null;
  duration_ms: number | null;
  current_stage: string | null;
  cancel_requested: boolean;
  error: string | null;
  source_count: number | null;
  claim_count: number | null;
  open_question_count: number | null;
  confidence: number | null;
  parent_run_id: string | null;
  follow_up_kind: string | null;
}

export interface QuestionOutcome {
  number: number;
  text: string;
  perspective: string;
  status: QuestionStatus;
  claim_labels: string[];
  independent_sources: number;
  searches_run: number;
  reason: string;
}

export interface SourceAssessment {
  relevance: number;
  quality: number;
  credibility: number;
  methodology: string;
  evidence_strength: number;
  recency: number | null;
}

export interface SourceRecord {
  reference_id: string;
  provider: string;
  kind: 'peer_reviewed' | 'preprint' | 'scholarly_other' | 'reference_work' | 'implementation' | 'discussion';
  title: string;
  url: string;
  authors: string[];
  published: string;
  venue: string | null;
  doi: string | null;
  source_ids: Record<string, string>;
  has_abstract: boolean;
  questions: number[];
  assessment: SourceAssessment;
  relevance_judged_by: 'model' | 'wording';
  read_status: 'extracted' | 'unusable' | 'context_only' | 'unread';
  independence_group: number | null;
  limitations: string[];
  access?: 'abstract_only' | 'metadata_only' | 'full_text';
  primary_or_secondary?: 'primary' | 'secondary' | 'unknown';
  extracted_claim_ids?: string[];
}

export type VerificationStatus =
  | 'independently_corroborated'
  | 'single_source_support'
  | 'contested'
  | 'unverified'
  | 'not_evaluated';

export interface ClaimRecord {
  label: string;
  reference_id: string;
  claim: string;
  passage: string;
  passage_location: string;
  passage_verbatim: boolean;
  kind: string;
  answers: number[];
  stance: string | null;
  verification: VerificationStatus;
  supporting?: string[];
  opposing?: string[];
}

export interface RelationRecord {
  a: string;
  b: string;
  relation: string;
  point: string;
  counted: boolean;
  shared_origin?: boolean;
}

export interface SearchRecord {
  round: number;
  source: string;
  query: string;
  perspective: string;
  question: number;
  status: string;
  returned: number;
  new_items: number;
  duplicates: number;
  off_topic: number;
  latency_ms: number;
  cached: boolean;
  error: string | null;
}

export interface GraphNode {
  id: string;
  node_type: 'source' | 'claim' | 'limitation' | 'statement' | 'context';
  text: string;
  source_url: string | null;
  metadata: Record<string, any>;
}

export interface GraphEdge {
  source_id: string;
  target_id: string;
  relation: string;
  score: number;
  evidence: string;
}

export interface EvidenceGraphData {
  nodes: Record<string, GraphNode>;
  edges: GraphEdge[];
  metrics?: Record<string, number>;
}

export interface InvestigationDetail extends InvestigationSummary {
  max_react_iterations: number | null;
  stop_reason: string | null;
  state_reasons: string[];
  questions: QuestionOutcome[];
  sources: SourceRecord[];
  claims: ClaimRecord[];
  relations: RelationRecord[];
  completion: {
    status: string;
    criteria: Record<string, boolean>;
    gaps: string[];
    question_coverage: number;
    answered_by: Record<string, string[]>;
  } | null;
  searches: SearchRecord[];
  brief: Record<string, any> | null;
  evidence_graph: EvidenceGraphData | null;
  trace: Array<Record<string, any>>;
  children: InvestigationSummary[];
  legacy_report: boolean;
  plan?: ResearchPlan | null;
  synthesis?: Synthesis | null;
  audit?: AuditReport | null;
  stop_cause?: string | null;
}

export interface PlannedQuestion {
  text: string;
  perspective: string;
  kind: string | null;
  required: boolean;
  added_by: 'agent' | 'planner';
}

export interface ResearchPlan {
  answer_type: 'definition' | 'explanation' | 'empirical' | 'open';
  concepts: string[];
  questions: PlannedQuestion[];
  required_criteria: string[];
  notes: string[];
}

export interface SynthesisSentence {
  text: string;
  claims: string[];
  strength: 'established' | 'reported' | 'uncertain';
}

export interface Synthesis {
  direct_answer: SynthesisSentence[];
  questions: Array<{ number: number; text: string; status: string; sentences: SynthesisSentence[] }>;
  agreements: string[];
  disagreements: string[];
  cannot_establish: string[];
  written_by: 'model' | 'evidence_only';
  rejected: Array<{ text: string; reason: string }>;
}

export interface AuditReport {
  audit_status: 'passed' | 'passed_with_warnings' | 'failed';
  blocking_issues: string[];
  warnings: string[];
  unsupported_claims: string[];
  missing_questions: string[];
  missing_evidence: string[];
  verification_failures: string[];
  required_actions: string[];
  checks_run: string[];
}

export interface ReportFinding {
  label: string;
  claim: string;
  category: 'verified_finding' | 'reported_finding' | 'background_statement';
  verification: string;
  passage: string;
  passage_verbatim: boolean;
  passage_location: string;
  source: { reference_id: string; title: string | null; url: string | null; kind: string | null; published: string | null };
  answers: number[];
}

export interface ReportRelation {
  a: string;
  b: string;
  point: string;
  a_text: string | null;
  b_text: string | null;
}

export interface ResearchReport {
  run_id: string;
  research_question: string;
  objectives: string | null;
  final_status: {
    research_state: ResearchState | null;
    run_status: string;
    reasons: string[];
    stop_reason: string | null;
    stop_cause?: string | null;
    stop_cause_text?: string | null;
  };
  direct_answer?: { sentences: SynthesisSentence[]; written_by: string | null; note: string };
  executive_synthesis?: {
    questions: Synthesis['questions'];
    agreements: string[];
    disagreements: string[];
    rejected: Synthesis['rejected'];
  };
  independent_confirmations?: ReportRelation[];
  contradiction_check?: string;
  cannot_establish?: string[];
  methodology?: {
    answer_type: string | null;
    required_criteria: string[];
    plan_notes: string[];
    searches: Array<Record<string, any>>;
    providers: string[];
    screened_by: string | null;
    sources_found: number;
    sources_read: number;
    sources_rejected_or_unusable: number;
    access: string;
    selection: string[];
  };
  audit?: AuditReport | null;
  executive_summary: { text: string | null; provenance: string; source_url: string | null };
  main_findings: ReportFinding[];
  other_findings: ReportFinding[];
  supporting_evidence: ReportRelation[];
  contradictory_evidence: ReportRelation[];
  limitations: Array<{ text: string; reference_id: string | null; title: string | null }>;
  unanswered_questions: QuestionOutcome[];
  questions: QuestionOutcome[];
  confidence: { value: number | null; reasons: string[]; state: 'evaluated' | 'not_evaluated' };
  agent_interpretations: {
    note: string;
    title: string | null;
    suggested_hook: string | null;
    content_angles: string[];
    audience_relevance: string | null;
  };
  unverified_hypotheses: { items: string[]; note: string };
  bibliography: Array<Record<string, any>>;
  legacy_report: boolean;
}

export interface Metric {
  key: string;
  label: string;
  group: 'research_quality' | 'execution';
  state: 'evaluated' | 'not_evaluated';
  value: number | null;
  display: string;
  higher_is_better: boolean | null;
  detail: string;
}

export interface MetricsResponse {
  run_id: string;
  technical: { run_status: string; error: string | null; stop_reason: string | null; succeeded: boolean };
  research: { research_state: ResearchState | null; reasons: string[] };
  metrics: Metric[];
}

export interface CompareResponse {
  a: Record<string, any>;
  b: Record<string, any>;
  metrics: Array<{ key: string; label: string; a: Metric; b: Metric; change: 'same' | 'improved' | 'deteriorated' | null }>;
  unresolved_in_b: QuestionOutcome[];
  question_changes: Array<{ text: string; a: string | null; b: string }>;
}

export type ChallengeKind =
  | 'why_trust_source'
  | 'unanswered_questions'
  | 'what_would_change'
  | 'methodology'
  | 'find_counter_evidence'
  | 'find_independent_confirmation'
  | 'investigate_contradiction'
  | 'investigate_open_questions'
  | 'custom_question';

export interface ChallengeResponse {
  mode: 'answer' | 'investigation';
  kind: ChallengeKind;
  answer: Record<string, any> | null;
  investigation: InvestigationSummary | null;
}
