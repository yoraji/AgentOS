export type RunStatus =
  | 'created'
  | 'queued'
  | 'running'
  | 'waiting_for_approval'
  | 'blocked'
  | 'cancelling'
  | 'completed'
  | 'failed'
  | 'cancelled';

export type OperationalState =
  | 'idle'
  | 'running'
  | 'completed'
  | 'failed'
  | 'waiting'
  | 'blocked'
  | 'human_review_required'
  | 'disabled'
  | 'unavailable';

export type ImplementationStatus = 'operational' | 'partial' | 'unavailable';
export type Severity = 'debug' | 'info' | 'warning' | 'error' | 'critical';
export type ApprovalStatus = 'pending' | 'approved' | 'rejected' | 'revision_requested';
export type ApprovalDecision = 'approve' | 'reject' | 'request_revision';
export type FindingState = 'evaluated' | 'not_evaluated' | 'insufficient_evidence' | 'evaluation_error';

export interface Page<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
}

export interface AgentSummary {
  agent_id: string;
  name: string;
  purpose: string;
  responsibilities: string[];
  implementation_status: ImplementationStatus;
  operational_state: OperationalState;
  model_provider: string | null;
  model_identifier: string | null;
  tool_count: number;
  dependencies: string[];
  active_runs: number;
  total_executions: number;
  failed_executions: number;
  last_execution_at: string | null;
  notes: string[];
}

export interface AgentDetail extends AgentSummary {
  configuration: Record<string, unknown>;
  recent_executions: Array<Record<string, unknown>>;
  recent_errors: RunEvent[];
}

export interface ToolSummary {
  name: string;
  description: string;
  owner_agent: string;
  parameters: Record<string, unknown>;
  timeout_seconds: number;
  available: boolean;
  permissions: string[];
  total_calls: number;
  successful_calls: number;
  failed_calls: number;
  last_executed_at: string | null;
}

export interface RunSummary {
  run_id: string;
  topic: string;
  execution_type: string;
  status: RunStatus;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  duration_ms: number | null;
  current_stage: string | null;
  cancel_requested: boolean;
  error: string | null;
  has_video: boolean;
  video_id: string | null;
  publish_status: string | null;
  quality_approved: boolean | null;
  approval_status: ApprovalStatus | null;
  pending_approval_id: string | null;
}

export interface RunDetail extends RunSummary {
  lifecycle: {
    current: RunStatus;
    permitted_transitions: RunStatus[];
    cancel_requested: boolean;
    cancellation_mode: string;
  };
  agents_involved: string[];
  run_dir: string | null;
  research: Record<string, any> | null;
  audience: Record<string, any> | null;
  script: Record<string, any> | null;
  script_versions: Array<Record<string, any>>;
  quality_reports: Array<Record<string, any>>;
  production: Record<string, any> | null;
  evidence_graph: Record<string, any> | null;
  evaluations: Array<Record<string, any>>;
  revisions: RevisionSummary[];
  approvals: ApprovalSummary[];
  errors: Array<Record<string, any>>;
  warnings: string[];
  artifacts: Array<{
    name: string;
    relative_path: string;
    url: string;
    size_bytes: number;
    kind: string;
    modified_at: string;
  }>;
  statistics: {
    event_count: number;
    react_steps: number;
    tool_failures: number;
    artifacts_count: number;
  };
}

export interface RunEvent {
  seq: number;
  event_id: string;
  run_id: string;
  agent_id: string | null;
  event_type: string;
  timestamp: string;
  status: string;
  severity: Severity;
  correlation_id: string | null;
  provenance: 'live' | 'historical_artifact';
  data: Record<string, any>;
}

export interface RunCreateRequest {
  task?: string | null;
  target_duration_seconds?: number | null;
  max_react_iterations?: number;
  produce_media?: boolean;
  illustrate_scenes?: boolean;
  pillar?: string | null;
  use_feedback?: boolean;
  discover_topic?: boolean;
  seed?: number | null;
  auto_evaluate?: boolean;
}

export interface ApprovalSummary {
  approval_id: string;
  run_id: string;
  video_id: string | null;
  version: number;
  status: ApprovalStatus;
  reason: string;
  proposed_action: string;
  requested_at: string;
  decided_at: string | null;
  actor_id: string | null;
  decision: ApprovalDecision | null;
  explanation: string | null;
  topic: string | null;
  has_video: boolean;
  decision_state: string | null;
  creative_score: number | null;
  factual_score: number | null;
  technical_score: number | null;
  critical_failures: Array<Record<string, any>>;
  warnings: string[];
}

export interface VideoSummary {
  video_id: string;
  run_id: string;
  version: number;
  title: string;
  topic: string;
  video_path: string;
  stream_url: string;
  poster_url: string | null;
  thumbnail_url: string | null;
  duration_seconds: number | null;
  created_at: string;
  production_status: string;
  evaluation_status: string;
  approval_status: string;
  image_provider: string | null;
  tts_provider: string | null;
}

export interface SceneInfo {
  scene_index: number;
  beat_type: string | null;
  start_seconds: number | null;
  end_seconds: number | null;
  duration_seconds: number | null;
  narration: string;
  caption: string;
  visual_prompt: string;
  diagram_label: string | null;
  image_url: string | null;
  motion_profile: string | null;
  transition: string | null;
  reused_image: boolean;
  reused_audio: boolean;
  weaknesses: Array<Record<string, any>>;
}

export interface VideoDetail extends VideoSummary {
  width: number | null;
  height: number | null;
  fps: number | null;
  script: Record<string, any> | null;
  transcript: Record<string, any> | null;
  scenes: SceneInfo[];
  evaluations: Array<Record<string, any>>;
  versions: VideoSummary[];
  assets_manifest: Record<string, any> | null;
}

export interface VideoComparison {
  run_id: string;
  base: VideoDetail;
  candidate: VideoDetail;
  beat_differences: Array<Record<string, any>>;
  version_comparison: Record<string, any> | null;
  evaluation_comparison: Record<string, any> | null;
}

export interface EvaluationSummary {
  report_id: string;
  run_id: string | null;
  video_id: string;
  version: number;
  created_at: string;
  decision_state: string;
  publish_status: string;
  creative_score: number | null;
  factual_score: number | null;
  technical_score: number | null;
  evaluated_dimensions: number;
  total_dimensions: number;
  critical_failures: number;
  evaluator_model: string | null;
}

export interface EvaluationFinding {
  finding_id: string;
  dimension: string;
  state: FindingState;
  score: number | null;
  abstained: boolean;
  abstention_reason: string | null;
  explanation: string;
  observation_ids: string[];
  confidence: number;
  source: string;
  limitations: string[];
  weaknesses: Array<Record<string, any>>;
  recommended_corrections: string[];
}

export interface EvidenceObservation {
  observation_id: string;
  source: string;
  method: string;
  kind: string;
  video_id: string;
  start_seconds: number;
  end_seconds: number | null;
  scene_index: number | null;
  metric: string;
  value: number | string | boolean;
  unit: string | null;
  detail: string;
  producer: string;
  confidence: number;
}

export interface EvaluationDetail extends EvaluationSummary {
  report: {
    report_id: string;
    schema_version: string;
    rubric_version: string;
    profile_id: string;
    duration_seconds: number;
    evaluator: Record<string, any>;
    observations: EvidenceObservation[];
    findings: EvaluationFinding[];
    critical_failures: Array<Record<string, any>>;
    track_scores: Record<string, number | null>;
    missing_evidence: string[];
    capabilities_unavailable: string[];
    created_at: string;
  };
  gate: {
    decision_state: string;
    publish_status: string;
    requires_human_review: boolean;
    blocking_failure_ids: string[];
    requested_observations: string[];
    reasons: string[];
  } | null;
  video_stream_url: string | null;
}

export interface RevisionSummary {
  revision_id: string;
  run_id: string;
  base_version: number;
  target_version: number;
  created_at: string;
  reason: string;
  status: string;
  accepted: boolean | null;
  requires_human_review: boolean;
  regenerated_scenes: number[];
  reused_scene_images: number[];
  reused_audio_scenes: number[];
  plan: Record<string, any> | null;
  comparison: Record<string, any> | null;
  errors: string[];
}

export interface ResearchSummary {
  run_id: string;
  topic: string;
  title: string;
  created_at: string;
  source_count: number;
  claim_count: number;
  unsupported_statements: number | null;
  confidence: number | null;
  content_pillar: string | null;
}

export interface ResearchDetail extends ResearchSummary {
  brief: Record<string, any>;
  audience: Record<string, any> | null;
  evidence_graph: {
    nodes: Record<string, { id: string; node_type: string; text: string; source_url: string | null; metadata: Record<string, any> }>;
    edges: Array<{ source_id: string; target_id: string; relation: string; score: number; evidence: string }>;
    metrics: Record<string, any>;
  } | null;
  script_beats: Array<Record<string, any>>;
  claim_checks: Array<Record<string, any>>;
}

export interface CapabilityStatus {
  capability_id: string;
  name: string;
  status: ImplementationStatus;
  summary: string;
  missing_components: string[];
  verified_notes: string[];
}

export interface SystemHealth {
  api_status: string;
  database_status: string;
  storage_status: string;
  storage_free_bytes: number | null;
  storage_total_bytes: number | null;
  ffmpeg_available: boolean;
  fonts_available: boolean;
  background_tasks_active: number;
  provider_keys_configured: Record<string, boolean>;
  recent_error_count: number;
  process: Record<string, any>;
  gpu_status: string;
}

export interface SystemOverview {
  health: SystemHealth;
  agents: AgentSummary[];
  run_stats: Record<string, any>;
  recent_activity: RunEvent[];
  priorities: {
    failed_runs: { total: number; items: RunSummary[] };
    pending_approvals: { total: number; items: ApprovalSummary[] };
    blocked_evaluations: { total: number; items: EvaluationSummary[] };
    recent_errors: { total: number; items: Array<Record<string, any>> };
  };
  capabilities: CapabilityStatus[];
}

export interface PerformanceVideo {
  video_id: string;
  run_id: string | null;
  title: string | null;
  topic: string | null;
  published_at: string | null;
  views: number;
  average_watch_time_seconds: number | null;
  completion_rate: number | null;
  likes: number | null;
  shares: number | null;
  saves: number | null;
  comments: number | null;
  new_followers: number | null;
  duration_seconds: number | null;
  content_pillar: string | null;
  hook_type: string | null;
  growth_index: number | null;
}

export interface PerformanceInsights {
  total_videos: number;
  total_views: number;
  min_sample_size: number;
  sufficient_data: boolean;
  pillar_ranking: Array<Record<string, any>>;
  hook_ranking: Array<Record<string, any>>;
  duration_ranking: Array<Record<string, any>>;
  top_converting_topics: Array<Record<string, any>>;
  underperforming_subjects: Array<Record<string, any>>;
  recommended_pillar_weights: Record<string, number>;
  preferred_hooks: string[];
  notes: string[];
}

/** ContentScout (POST /api/v1/topics/scout). Sources and figures come from the Scout's tools, never the model. */
export interface ScoutTrendSignal {
  keyword: string;
  source: string;
  metric: string;
  value: number;
  captured_at: string;
  url: string | null;
}

export interface ScoutPick {
  proposal_id: string;
  angle: string;
  hook: string;
  reason: string;
  pillar: 'psychology_discipline' | 'ai_technology_future' | 'science_discoveries';
  based_on: string;
  source_kind: string;
  source_urls: string[];
  trend_signal: ScoutTrendSignal | null;
  /** Technical keywords the evidence was matched on (title and abstract). */
  research_query: string;
  evidence_depth: number | null;
  /** Best-matching cited works: "title (year, cited N)". */
  evidence_examples: string[];
}

export interface ScoutCandidate {
  candidate_id: string;
  topic: string;
  source_kind: string;
  source_urls: string[];
  trend_signal: ScoutTrendSignal | null;
  research_query: string | null;
  evidence_depth: number | null;
}

export interface ScoutResult {
  picks: ScoutPick[];
  candidates: ScoutCandidate[];
  status: string;
  stop_reason: string | null;
  iterations: number;
  decision_mode: string;
  candidates_seen: number;
  notes: string[];
}

/** A Content Scout run (GET /api/v1/scouts, /api/v1/scouts/{run_id}). */
export interface ScoutRunSummary {
  run_id: string;
  status: string;
  created_at: string;
  completed_at: string | null;
  duration_ms: number | null;
  current_stage: string | null;
  cancel_requested: boolean;
  error: string | null;
  pick_count: number | null;
  candidates_seen: number | null;
  decision_mode: string | null;
}

export interface ScoutRunDetail extends ScoutRunSummary {
  result: ScoutResult | null;
}
