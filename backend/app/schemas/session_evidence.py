"""
CrossTrace Session Behavioral Evidence, API Telemetry, and Downloadable Report Schemas.
"""

from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field


class SessionApiCallRecord(BaseModel):
    session_id: str = Field(..., description="Associated session identifier")
    request_id: int = Field(..., description="Unique auto-incrementing request ID")
    sequence_number: int = Field(..., description="Monotonically increasing sequence number within session")
    endpoint: str = Field(..., description="Accessed API endpoint path (sanitized without query parameters)")
    http_method: str = Field(..., description="HTTP Method (GET, POST, etc.)")
    status_code: int = Field(..., description="HTTP Response status code")
    response_time_ms: float = Field(..., description="Server response processing duration in ms")
    request_size_bytes: int = Field(default=0, description="Request size in bytes")
    response_size_bytes: int = Field(default=0, description="Response size in bytes")
    param_keys: List[str] = Field(default_factory=list, description="Parameter names only (never values)")
    payload_keys: List[str] = Field(default_factory=list, description="Payload field names only (never values)")
    timestamp: str = Field(..., description="ISO 8601 server timestamp")
    client_timestamp: Optional[int] = Field(default=None, description="Client epoch ms timestamp")
    server_timestamp: Optional[int] = Field(default=None, description="Server epoch ms timestamp")


class SessionApiAnalysis(BaseModel):
    total_calls: int = Field(..., description="Total count of API requests recorded for this session")
    call_rate_per_sec: float = Field(..., description="Requests per second over active session duration")
    burst_count_250ms: int = Field(..., description="Requests occurring within 250ms of the preceding request")
    rapid_burst_count_100ms: int = Field(..., description="Requests occurring within 100ms of the preceding request")
    min_interval_ms: Optional[float] = Field(default=None, description="Shortest duration observed between successive requests")
    mean_interval_ms: Optional[float] = Field(default=None, description="Average duration observed between successive requests")
    unique_endpoints_count: int = Field(..., description="Distinct API endpoint paths accessed")
    endpoint_frequencies: Dict[str, int] = Field(default_factory=dict, description="Count of calls per endpoint")
    status_code_distribution: Dict[str, int] = Field(default_factory=dict, description="Count of responses by HTTP status")
    suspicious_patterns: List[str] = Field(default_factory=list, description="Identified suspicious or anomalous API consumption patterns")
    human_like_patterns: List[str] = Field(default_factory=list, description="Identified natural user-paced API consumption patterns")


class SessionApiCallsResponse(BaseModel):
    session_id: str
    total_calls: int
    records: List[SessionApiCallRecord]
    analysis: SessionApiAnalysis


class SessionFeatureItem(BaseModel):
    key: str = Field(..., description="Canonical feature column identifier")
    label: str = Field(..., description="Human-readable feature name")
    category: str = Field(..., description="Behavioral group (Mouse, Click, Keyboard, Scroll, Navigation, Visibility, Cross-Session)")
    value: Optional[float] = Field(default=None, description="Observed feature value, or null if telemetry is unavailable")
    is_available: bool = Field(..., description="True if sufficient interaction telemetry exists for this feature")
    is_model_used: bool = Field(..., description="True if actively fed as an input feature into the active ML model")
    description: str = Field(..., description="Detailed description of what the feature measures")
    unit: Optional[str] = Field(default=None, description="Measurement unit (px, ms, px/ms, etc.)")


class SessionFeaturesResponse(BaseModel):
    session_id: str
    active_model: str
    total_features_count: int
    available_features_count: int
    features: List[SessionFeatureItem]
    features_by_category: Dict[str, List[SessionFeatureItem]]


class SessionEvidenceSummary(BaseModel):
    mouse_evidence: Dict[str, Any]
    click_evidence: Dict[str, Any]
    scroll_evidence: Dict[str, Any]
    keyboard_evidence: Dict[str, Any]
    navigation_evidence: Dict[str, Any]
    api_evidence: Dict[str, Any]


class SessionReportResponse(BaseModel):
    session_id: str
    generated_at: str
    execution_scenario: str = "Unknown"
    classification: Literal["HUMAN", "AUTOMATED", "UNKNOWN", "BOT", "UNCERTAIN"]
    behavioral_integrity_score: float
    decision: Literal["ALLOW", "CHALLENGE", "RATE_LIMIT", "BLOCK"]
    decision_reason: str
    model_output: Dict[str, Any]
    multi_signal_scores: Dict[str, float]
    behavioral_evidence: SessionEvidenceSummary
    features: List[SessionFeatureItem]
    api_calls: SessionApiCallsResponse
    main_reasons: List[str]
    human_like_observations: List[str]
    suspicious_observations: List[str]
    unavailable_signals_and_limitations: List[str]
