"""
CrossTrace Phase 1: Benchmark Endpoint Schemas and Constants.

Defines the response contract for the isolated Phase 1 live telemetry
benchmark diagnostic endpoint:
GET /api/benchmark/phase1/{session_id}

Safety Guarantees:
- Pure diagnostic feature extraction only.
- Strict isolation from production ML inference (Experiment A/B) and risk_service.
- Explicit non-production disclaimers and distribution difference notices.
"""

from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

# Documented Phase 1 training jump threshold derived from canonical 105 training sessions (P99.5)
PHASE1_TRAINING_D_JUMP: float = 79.006329

BENCHMARK_DISCLAIMER: str = (
    "Offline Benchmark Diagnostic — Not for Production Security Gating. "
    "Live browser SDK telemetry has known distribution differences from the offline dataset."
)

BENCHMARK_DISTRIBUTION_WARNING: str = (
    "Live SDK telemetry has known distribution differences from the offline dataset "
    "(e.g. click/scroll density, hardware sampling rates, interaction context). "
    "These extracted features are provided solely for offline comparative research "
    "and must not be used for production bot probability scoring or security policy gating."
)


class Phase1BenchmarkResponse(BaseModel):
    """
    Response model for Phase 1 live telemetry diagnostic benchmark.
    """
    session_id: str = Field(..., description="Canonical session identifier")
    benchmark_disclaimer: str = Field(
        default=BENCHMARK_DISCLAIMER,
        description="Mandatory diagnostic benchmark disclaimer"
    )
    is_suitable_for_extraction: bool = Field(
        ...,
        description="True if telemetry is continuous and valid; False if sequence breaks or malformations were detected"
    )
    status: str = Field(
        ...,
        description="Processing status ('OK', 'REJECTED_SEQUENCE_BREAK', 'EMPTY_MOVEMENTS')"
    )
    rejection_reason: Optional[str] = Field(
        default=None,
        description="Explanation when a session is rejected by the fail-closed adapter"
    )
    features: Optional[Dict[str, Optional[float]]] = Field(
        default=None,
        description="The 11 frozen Phase 1 scale-free behavioral features (null for rejected sessions or below N_min)"
    )
    observation_counts: Optional[Dict[str, int]] = Field(
        default=None,
        description="Observation counts per feature group"
    )
    diagnostics: Dict[str, Any] = Field(
        default_factory=dict,
        description="Detailed adapter diagnostics including valid segments and sequence break details"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Diagnostic benchmark metadata, D_jump provenance, and isolation affirmations"
    )
