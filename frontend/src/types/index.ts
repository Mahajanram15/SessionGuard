export type SecurityDecision = 'ALLOW' | 'CHALLENGE' | 'RATE_LIMIT' | 'BLOCK';

export interface HealthResponse {
  status: string;
  version: string;
  timestamp: string;
  components: Record<string, string>;
}

export interface ModelCandidateSummary {
  status: 'available' | 'unavailable';
  model_name: string;
  model_version?: string | null;
  feature_count: number;
  artifact_sha256?: string | null;
  error?: string | null;
}

export interface ModelStatusResponse {
  status: 'available' | 'unavailable';
  active_model: string;
  model_name: string;
  model_type?: string | null;
  model_version?: string | null;
  score_label: string;
  decision_threshold: number;
  feature_count: number;
  artifact_sha256?: string | null;
  model_path?: string | null;
  manifest_path?: string | null;
  error?: string | null;
  available_models?: Record<string, ModelCandidateSummary>;
}

export interface RiskSignals {
  browser_score: number;
  api_anomaly_score: number;
  api_structure_score: number;
  sequence_score: number;
  frequency_score: number;
  cross_layer_discordance: number;
}

export interface ModelInferenceDetail {
  status: 'available' | 'unavailable' | 'prediction_not_ready' | 'insufficient_telemetry';
  active_model?: 'experiment_a' | 'experiment_b' | string;
  score_label?: string;
  model_name?: string;
  model_version?: string;
  model_type?: string;
  predicted_class?: 'HUMAN' | 'AUTOMATED';
  predicted_label?: number;
  probability_automated?: number;
  probability_human?: number;
  decision_threshold?: number;
  explanation_note?: string;
}

export interface RiskResponse {
  session_id: string;
  behavioral_integrity_score: number;
  signals: RiskSignals;
  decision: {
    action: SecurityDecision;
    reason: string;
    enacted_at: string;
  };
  last_evaluated_at: string;
  ml_inference?: ModelInferenceDetail;
}

export interface ShapFeatureContribution {
  feature_name: string;
  feature_value: number;
  shap_value: number;
  description: string;
}

export interface RuleTrigger {
  rule_id: string;
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  message: string;
}

export interface ExplanationResponse {
  session_id: string;
  behavioral_integrity_score: number;
  decision: SecurityDecision;
  shap_contributions: ShapFeatureContribution[];
  rule_triggers: RuleTrigger[];
  ml_inference?: ModelInferenceDetail;
}

export interface DashboardStats {
  total_sessions: number;
  active_sessions: number;
  average_risk_score: number;
  decision_distribution: Record<SecurityDecision, number>;
  recent_flagged_sessions: Array<{
    session_id: string;
    risk_score: number;
    decision: string;
    primary_reason: string;
    timestamp: string;
  }>;
}

// ------------------------------------------------------------------------------
// Mock Domain & API Telemetry Types (Experiment B)
// ------------------------------------------------------------------------------

export interface ProductItem {
  id: string;
  name: string;
  category: string;
  price: number;
  rating: number;
  description: string;
  in_stock: boolean;
}

export interface ProductListResponse {
  products: ProductItem[];
  total: number;
  page: number;
  page_size: number;
  category?: string | null;
}

export interface ProductDetailResponse {
  id: string;
  name: string;
  category: string;
  price: number;
  rating: number;
  description: string;
  specifications: Record<string, any>;
  in_stock: boolean;
}

export interface SearchResponse {
  query: string;
  results: ProductItem[];
  total_results: number;
  limit: number;
}

export interface SearchFilterResponse {
  filter: string;
  sort: string;
  results: ProductItem[];
  total_results: number;
}

export interface CatalogResponse {
  category?: string | null;
  categories: string[];
  featured_products: ProductItem[];
  total_catalog_items: number;
}

export interface CartItemResponse {
  status: string;
  item_id: string;
  quantity: number;
  message: string;
}

export interface CheckoutVerifyResponse {
  status: string;
  shipping_method: string;
  currency: string;
  is_valid: boolean;
  message: string;
}

export interface ApiTelemetryRecord {
  session_id: string;
  endpoint: string;
  http_method: string;
  status_code: number;
  response_time_ms: number;
  request_size_bytes?: number;
  response_size_bytes?: number;
  headers_fingerprint?: string;
  client_timestamp?: number;
  param_keys?: string[];
  payload_keys?: string[];
}

export interface DomainApiResult<T> {
  data: T | null;
  error: Error | null;
  status: number;
  responseTimeMs: number;
}

// ------------------------------------------------------------------------------
// LearnSphere E-Learning Domain Types
// ------------------------------------------------------------------------------

export interface QuizOption {
  id: string;
  text: string;
}

export interface QuizQuestion {
  id: string;
  question: string;
  options: QuizOption[];
  correct_option_id: string;
  explanation: string;
}

export interface LessonItem {
  id: string;
  title: string;
  duration_minutes: number;
  order: number;
  video_url: string;
  description: string;
  quiz?: QuizQuestion[] | null;
}

export interface CourseItem {
  id: string;
  title: string;
  category: string;
  difficulty: string;
  duration_hours: number;
  instructor: string;
  rating: number;
  review_count: number;
  price: number;
  is_free: boolean;
  description: string;
  thumbnail_url: string;
  lesson_count: number;
}

export interface CourseDetailResponse extends CourseItem {
  learning_objectives: string[];
  prerequisites: string[];
  lessons: LessonItem[];
  enrollment_count: number;
}

export interface CourseListResponse {
  courses: CourseItem[];
  total: number;
  page: number;
  page_size: number;
  category?: string | null;
  difficulty?: string | null;
}

export interface CourseSearchResponse {
  query: string;
  results: CourseItem[];
  total_results: number;
  limit: number;
}

export interface EnrollmentResponse {
  status: string;
  enrollment_id: string;
  course_id: string;
  course_title: string;
  plan_type: string;
  is_demo: boolean;
  enrolled_at: string;
  message: string;
}

// ------------------------------------------------------------------------------
// Student Progress State Types (Session-Local Demo)
// ------------------------------------------------------------------------------

export interface QuizAttempt {
  lessonId: string;
  score: number;
  totalQuestions: number;
  passed: boolean;
  completedAt: string;
}

export interface CourseProgressRecord {
  completedLessonIds: string[];
  quizAttempts: Record<string, QuizAttempt>;
}

export type LearnerProgressState = Record<string, CourseProgressRecord>;

// ------------------------------------------------------------------------------
// Phase 1 Live Telemetry Benchmark Diagnostic Types
// ------------------------------------------------------------------------------

export interface Phase1BenchmarkObservationCounts {
  n_moves?: number;
  n_transitions?: number;
  n_pos_intervals?: number;
  n_angle_transitions?: number;
  n_clicks?: number;
  n_scrolls?: number;
  [key: string]: number | undefined;
}

export interface Phase1BenchmarkDiagnostics {
  n_raw_events?: number;
  n_moves_received?: number;
  n_duplicate_timestamps?: number;
  n_negative_dt?: number;
  n_zero_distance_moves?: number;
  n_missing_coords?: number;
  n_malformed_moves?: number;
  n_sequence_breaks?: number;
  has_sequence_break?: boolean;
  segments_count?: number;
  valid_segments_lengths?: number[];
  longest_segment_length?: number;
  total_valid_movement_events?: number;
  wall_clock_span_ms?: number;
  is_suitable_for_extraction?: boolean;
  status?: string;
  rejection_reason?: string | null;
  [key: string]: any;
}

export interface Phase1BenchmarkMetadata {
  endpoint?: string;
  benchmark_label?: string;
  d_jump_applied?: number;
  d_jump_source?: string;
  evaluation_mode?: string;
  production_inference_invoked?: boolean;
  model_score_returned?: boolean;
  security_decision_returned?: boolean;
  distribution_warning?: string;
  [key: string]: any;
}

export interface Phase1BenchmarkResponse {
  session_id: string;
  benchmark_disclaimer: string;
  is_suitable_for_extraction: boolean;
  status: 'OK' | 'REJECTED_SEQUENCE_BREAK' | 'EMPTY_MOVEMENTS' | string;
  rejection_reason?: string | null;
  features?: Record<string, number | null> | null;
  observation_counts?: Phase1BenchmarkObservationCounts | null;
  diagnostics: Phase1BenchmarkDiagnostics;
  metadata: Phase1BenchmarkMetadata;
}




