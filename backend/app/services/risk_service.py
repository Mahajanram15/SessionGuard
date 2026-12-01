from datetime import datetime, timezone
from typing import Dict, Any, Optional, List, Union
from backend.app.schemas.risk import (
    RiskResponse,
    RiskSignals,
    RiskDecision,
    ExplanationResponse,
    ShapFeatureContribution,
    RuleTrigger,
)
from backend.app.schemas.dashboard import DashboardStatsResponse, FlaggedSessionItem
from backend.app.services.session_service import session_service

def _normalize_utc_datetime(dt_val: Any) -> datetime:
    """Safely converts string, int/float, or naive/aware datetime into timezone-aware UTC datetime."""
    if dt_val is None:
        return datetime.now(timezone.utc)
    if isinstance(dt_val, str):
        try:
            clean_str = dt_val.replace("Z", "+00:00")
            parsed = datetime.fromisoformat(clean_str)
            return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
        except Exception:
            return datetime.now(timezone.utc)
    if isinstance(dt_val, (int, float)):
        try:
            if dt_val > 1e11:  # Epoch milliseconds
                return datetime.fromtimestamp(dt_val / 1000.0, tz=timezone.utc)
            return datetime.fromtimestamp(dt_val, tz=timezone.utc)
        except Exception:
            return datetime.now(timezone.utc)
    if isinstance(dt_val, datetime):
        return dt_val.replace(tzinfo=timezone.utc) if dt_val.tzinfo is None else dt_val.astimezone(timezone.utc)
    return datetime.now(timezone.utc)


def _normalize_session_start_time(dt_val: Any) -> Optional[datetime]:
    """Safely converts session creation/start timestamp into timezone-aware UTC datetime. Returns None if missing or invalid."""
    if dt_val is None:
        return None
    if isinstance(dt_val, datetime):
        return dt_val.replace(tzinfo=timezone.utc) if dt_val.tzinfo is None else dt_val.astimezone(timezone.utc)
    if isinstance(dt_val, (int, float)):
        try:
            if dt_val > 1e11:  # Epoch milliseconds
                return datetime.fromtimestamp(dt_val / 1000.0, tz=timezone.utc)
            return datetime.fromtimestamp(dt_val, tz=timezone.utc)
        except Exception:
            return None
    if isinstance(dt_val, str):
        try:
            clean_str = dt_val.replace("Z", "+00:00")
            parsed = datetime.fromisoformat(clean_str)
            return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
        except Exception:
            return None
    return None

class RiskService:
    """
    Risk service orchestrating cross-layer behavioral score retrieval and explainability summaries.
    """
    def __init__(self):
        self._mock_risk_store: Dict[str, Dict[str, Any]] = {}
        self._multi_signal_cache: Dict[str, Dict[str, Any]] = {}

    def _get_eval_data(self, session_id: str, session: Optional[Dict[str, Any]], active_model: str) -> Dict[str, Any]:
        from backend.app.services.behavior_evidence_service import behavior_evidence_service
        events_cnt = len(session_service.get_session_events(session_id) or [])
        apis_cnt = len(session_service.get_session_api_requests(session_id) or [])
        status_val = session.get("status") if isinstance(session, dict) else None
        cache_key = f"{session_id}:{active_model}:{events_cnt}:{apis_cnt}:{status_val}"
        if cache_key in self._multi_signal_cache:
            return self._multi_signal_cache[cache_key]
        eval_data = behavior_evidence_service.evaluate_multi_signal_classification(session_id)
        if status_val == "COMPLETED":
            self._multi_signal_cache[cache_key] = eval_data
        return eval_data

    async def get_risk_score(self, session_id: str) -> RiskResponse:
        now = datetime.now(timezone.utc)
        session = session_service.get_session(session_id)
        from backend.app.services.ml_inference_service import ml_inference_service
        from backend.app.schemas.risk import ModelInferenceDetail

        ml_pred = session_service.get_session_prediction(session_id)
        ml_inference_detail: Optional[ModelInferenceDetail] = None

        if ml_pred and ml_pred.get("status") == "success":
            prob_auto = float(ml_pred["probability_automated"])
            browser_score = round(prob_auto, 3)
            ml_inference_detail = ModelInferenceDetail(
                status="available",
                active_model=ml_pred.get("active_model", "experiment_a"),
                score_label=ml_pred.get("score_label", "Uncalibrated Model Score"),
                model_version=ml_pred.get("model_version"),
                model_type=ml_pred.get("model_type"),
                predicted_class=ml_pred.get("predicted_class"),
                predicted_label=ml_pred.get("predicted_label"),
                probability_automated=round(prob_auto, 4),
                probability_human=round(float(ml_pred.get("probability_human", 1.0 - prob_auto)), 4),
                decision_threshold=ml_pred.get("decision_threshold", 0.50),
                explanation_note=ml_pred.get("demonstration_note", "Pilot demonstration model fitted on 53 Phase 1 development sessions."),
            )
        else:
            # Model inference not available or telemetry pending
            active_mod = ml_inference_service.active_model
            if not ml_inference_service.is_ready:
                inferred_status = "unavailable"
                active_err = (
                    ml_inference_service._load_error_b
                    if active_mod == "experiment_b"
                    else ml_inference_service._load_error
                )
                note = f"ML model artifact unavailable: {active_err}"
            elif session and session.get("status") == "ACTIVE":
                inferred_status = "prediction_not_ready"
                note = "Session is currently ACTIVE; full ML inference is finalized upon session completion."
            else:
                inferred_status = "insufficient_telemetry"
                req_count = 12 if active_mod == "experiment_b" else 64
                note = f"Insufficient event telemetry (<5 events) to construct {req_count}-feature vector."

            browser_score = 0.12  # Foundation baseline heuristic fallback
            ml_inference_detail = ModelInferenceDetail(
                status=inferred_status,
                active_model=active_mod,
                score_label=ml_inference_service.score_label,
                model_version=ml_inference_service.model_version if ml_inference_service.is_ready else None,
                model_type=ml_inference_service.model_type if ml_inference_service.is_ready else None,
                decision_threshold=0.50,
                explanation_note=note,
            )

        eval_data = self._get_eval_data(session_id, session, ml_inference_service.active_model)

        browser_score = eval_data["multi_signal_scores"]["browser_score"]
        api_score = eval_data["multi_signal_scores"]["api_anomaly_score"]
        api_struct_score = eval_data["multi_signal_scores"]["api_structure_score"]
        seq_score = eval_data["multi_signal_scores"]["sequence_score"]
        freq_score = eval_data["multi_signal_scores"]["frequency_score"]
        cross_disc = eval_data["multi_signal_scores"]["cross_layer_discordance"]
        integrity_score = eval_data["behavioral_integrity_score"]
        decision_action = eval_data["decision"]
        reason = eval_data["decision_reason"]

        return RiskResponse(
            session_id=session_id,
            behavioral_integrity_score=integrity_score,
            signals=RiskSignals(
                browser_score=browser_score,
                api_anomaly_score=api_score,
                api_structure_score=api_struct_score,
                sequence_score=seq_score,
                frequency_score=freq_score,
                cross_layer_discordance=round(cross_disc, 3),
            ),
            decision=RiskDecision(
                action=decision_action,
                reason=reason,
                enacted_at=now,
            ),
            last_evaluated_at=now,
            ml_inference=ml_inference_detail,
        )

    async def get_explanation(self, session_id: str) -> ExplanationResponse:
        session = session_service.get_session(session_id)
        risk = await self.get_risk_score(session_id)
        from backend.app.services.ml_inference_service import ml_inference_service

        features = session_service.get_session_features(session_id)
        shap_contributions: List[ShapFeatureContribution] = []

        if features and ml_inference_service.is_ready:
            raw_shap = ml_inference_service.explain_from_features(features, top_k=5)
            for item in raw_shap:
                shap_contributions.append(
                    ShapFeatureContribution(
                        feature_name=item["feature_name"],
                        feature_value=item["feature_value"],
                        shap_value=item["shap_value"],
                        description=item["description"],
                    )
                )

        # Task 3: If SHAP data is unavailable or has no non-zero feature attributions,
        # return empty list rather than inventing fabricated fallback features.

        rules = []
        if risk.behavioral_integrity_score >= 0.35:
            rules.append(
                RuleTrigger(
                    rule_id="RULE_BEHAVIORAL_DEVIATION",
                    severity="MEDIUM",
                    message="Trajectory straightness or velocity variance exceeds standard human baseline."
                )
            )

        eval_data = self._get_eval_data(session_id, session, ml_inference_service.active_model)

        return ExplanationResponse(
            session_id=session_id,
            behavioral_integrity_score=risk.behavioral_integrity_score,
            decision=risk.decision.action,
            classification=eval_data.get("classification"),
            execution_scenario=eval_data.get("execution_scenario"),
            shap_contributions=shap_contributions,
            rule_triggers=rules,
            ml_inference=risk.ml_inference,
            main_reasons=eval_data.get("main_reasons", []),
            human_like_observations=eval_data.get("human_like_observations", []),
            suspicious_observations=eval_data.get("suspicious_observations", []),
            unavailable_signals_and_limitations=eval_data.get("unavailable_signals_and_limitations", []),
        )

    async def get_dashboard_stats(self) -> DashboardStatsResponse:
        sessions = session_service.get_all_sessions()
        total = max(len(sessions), 1)
        active = sum(1 for s in sessions.values() if s.get("status") == "ACTIVE")

        decision_dist = {"ALLOW": 0, "CHALLENGE": 0, "RATE_LIMIT": 0, "BLOCK": 0}
        total_risk = 0.0
        flagged: List[FlaggedSessionItem] = []

        from backend.app.services.ml_inference_service import ml_inference_service
        active_mod = ml_inference_service.active_model

        for s_id, s in sessions.items():
            eval_data = self._get_eval_data(s_id, s, active_mod)

            integrity_score = float(eval_data.get("behavioral_integrity_score", 0.15))
            total_risk += integrity_score

            dec = str(eval_data.get("decision", "ALLOW"))
            if dec not in decision_dist:
                decision_dist[dec] = 0
            decision_dist[dec] += 1

            raw_start = None
            if isinstance(s, dict):
                raw_start = s.get("start_time") or s.get("created_at") or s.get("collection_timestamp")
            start_dt = _normalize_session_start_time(raw_start)
            ts = start_dt if start_dt is not None else datetime(1970, 1, 1, tzinfo=timezone.utc)
            reason = str(eval_data.get("decision_reason", "Multi-signal behavioral integrity evaluation."))

            flagged.append(
                FlaggedSessionItem(
                    session_id=s_id,
                    risk_score=round(integrity_score, 3),
                    decision=dec,
                    primary_reason=reason,
                    timestamp=ts,
                    start_time=start_dt,
                    classification=str(eval_data.get("classification", "UNKNOWN")),
                    execution_scenario=str(eval_data.get("execution_scenario", "Unknown")),
                )
            )

        avg_risk = round(total_risk / max(len(sessions), 1), 3)
        epoch_min = datetime(1970, 1, 1, tzinfo=timezone.utc)
        flagged.sort(
            key=lambda item: (1, item.start_time) if item.start_time is not None else (0, epoch_min),
            reverse=True,
        )

        return DashboardStatsResponse(
            total_sessions=total,
            active_sessions=active,
            average_risk_score=avg_risk if sessions else 0.18,
            decision_distribution=decision_dist if sessions else {"ALLOW": 1, "CHALLENGE": 0, "RATE_LIMIT": 0, "BLOCK": 0},
            recent_flagged_sessions=flagged,
        )

risk_service = RiskService()
