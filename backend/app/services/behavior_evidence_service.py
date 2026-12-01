"""
CrossTrace Behavior Evidence & Session Reporting Service.

Orchestrates:
1. Multi-signal behavioral feature inspection across all 76 features.
2. Per-session API call telemetry recording, frequency, and burst analysis.
3. Multi-signal HUMAN / BOT / UNCERTAIN classification and explainability.
4. Per-session downloadable audit report generation (PDF and JSON).
"""

from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone
import math
import numpy as np

from backend.app.services.session_service import session_service
from backend.app.services.ml_inference_service import ml_inference_service, FEATURE_DESCRIPTIONS
from ml.features.extractor import FEATURE_COLUMNS
from backend.app.schemas.session_evidence import (
    SessionApiCallRecord,
    SessionApiAnalysis,
    SessionApiCallsResponse,
    SessionFeatureItem,
    SessionFeaturesResponse,
    SessionEvidenceSummary,
    SessionReportResponse,
)

FEATURE_CATEGORIES: Dict[str, Tuple[str, Optional[str]]] = {
    # Mouse Dynamics
    "mouse_event_count": ("Mouse Dynamics", "events"),
    "mouse_session_duration_ms": ("Mouse Dynamics", "ms"),
    "mouse_total_distance_px": ("Mouse Dynamics", "px"),
    "mouse_mean_velocity": ("Mouse Dynamics", "px/ms"),
    "mouse_std_velocity": ("Mouse Dynamics", "px/ms"),
    "mouse_max_velocity": ("Mouse Dynamics", "px/ms"),
    "mouse_mean_acceleration": ("Mouse Dynamics", "px/ms²"),
    "mouse_std_acceleration": ("Mouse Dynamics", "px/ms²"),
    "mouse_max_acceleration": ("Mouse Dynamics", "px/ms²"),
    "mouse_direction_change_count": ("Mouse Dynamics", "changes"),
    "mouse_direction_change_rate": ("Mouse Dynamics", "changes/px"),
    "mouse_mean_direction_change": ("Mouse Dynamics", "rad"),
    "mouse_pause_count": ("Mouse Dynamics", "pauses"),
    "mouse_mean_pause_ms": ("Mouse Dynamics", "ms"),
    "mouse_max_pause_ms": ("Mouse Dynamics", "ms"),
    "mouse_path_straightness": ("Mouse Dynamics", "ratio"),
    # Click Dynamics
    "click_count": ("Click Dynamics", "clicks"),
    "click_rate": ("Click Dynamics", "clicks/s"),
    "mean_click_interval_ms": ("Click Dynamics", "ms"),
    "std_click_interval_ms": ("Click Dynamics", "ms"),
    "min_click_interval_ms": ("Click Dynamics", "ms"),
    "max_click_interval_ms": ("Click Dynamics", "ms"),
    "double_click_rate": ("Click Dynamics", "ratio"),
    "button_click_ratio": ("Click Dynamics", "ratio"),
    "link_click_ratio": ("Click Dynamics", "ratio"),
    "input_click_ratio": ("Click Dynamics", "ratio"),
    "other_click_ratio": ("Click Dynamics", "ratio"),
    # Keystroke Dynamics
    "key_event_count": ("Keystroke Dynamics", "keys"),
    "mean_dwell_ms": ("Keystroke Dynamics", "ms"),
    "std_dwell_ms": ("Keystroke Dynamics", "ms"),
    "min_dwell_ms": ("Keystroke Dynamics", "ms"),
    "max_dwell_ms": ("Keystroke Dynamics", "ms"),
    "mean_flight_ms": ("Keystroke Dynamics", "ms"),
    "std_flight_ms": ("Keystroke Dynamics", "ms"),
    "min_flight_ms": ("Keystroke Dynamics", "ms"),
    "max_flight_ms": ("Keystroke Dynamics", "ms"),
    "mean_inter_key_interval_ms": ("Keystroke Dynamics", "ms"),
    "std_inter_key_interval_ms": ("Keystroke Dynamics", "ms"),
    "typing_speed": ("Keystroke Dynamics", "char/s"),
    "backspace_rate": ("Keystroke Dynamics", "ratio"),
    "paste_rate": ("Keystroke Dynamics", "ratio"),
    # Scroll Patterns
    "scroll_event_count": ("Scroll Patterns", "scrolls"),
    "total_scroll_distance": ("Scroll Patterns", "px"),
    "mean_scroll_velocity": ("Scroll Patterns", "px/ms"),
    "std_scroll_velocity": ("Scroll Patterns", "px/ms"),
    "max_scroll_velocity": ("Scroll Patterns", "px/ms"),
    "upward_scroll_ratio": ("Scroll Patterns", "ratio"),
    "downward_scroll_ratio": ("Scroll Patterns", "ratio"),
    "scroll_direction_change_count": ("Scroll Patterns", "changes"),
    "mean_scroll_interval_ms": ("Scroll Patterns", "ms"),
    "scroll_burst_count": ("Scroll Patterns", "bursts"),
    # Navigation & Routing
    "navigation_count": ("Navigation & Routing", "routes"),
    "unique_route_count": ("Navigation & Routing", "unique"),
    "mean_page_dwell_ms": ("Navigation & Routing", "ms"),
    "std_page_dwell_ms": ("Navigation & Routing", "ms"),
    "min_page_dwell_ms": ("Navigation & Routing", "ms"),
    "max_page_dwell_ms": ("Navigation & Routing", "ms"),
    "navigation_rate": ("Navigation & Routing", "routes/min"),
    "repeated_route_count": ("Navigation & Routing", "routes"),
    "route_repetition_ratio": ("Navigation & Routing", "ratio"),
    # Visibility & Focus
    "visibility_event_count": ("Visibility & Focus", "events"),
    "hidden_event_count": ("Visibility & Focus", "events"),
    "focus_event_count": ("Visibility & Focus", "events"),
    "blur_event_count": ("Visibility & Focus", "events"),
    "total_time_away_ms": ("Visibility & Focus", "ms"),
    "mean_time_away_ms": ("Visibility & Focus", "ms"),
    "max_time_away_ms": ("Visibility & Focus", "ms"),
    "time_away_ratio": ("Visibility & Focus", "ratio"),
    # Cross-Channel Ratios
    "session_duration_ms": ("Cross-Channel Ratios", "ms"),
    "total_behavior_event_count": ("Cross-Channel Ratios", "events"),
    "events_per_second": ("Cross-Channel Ratios", "events/s"),
    "active_behavior_duration_ms": ("Cross-Channel Ratios", "ms"),
    "interaction_density": ("Cross-Channel Ratios", "events/ms"),
    "mouse_to_click_ratio": ("Cross-Channel Ratios", "ratio"),
    "click_to_navigation_ratio": ("Cross-Channel Ratios", "ratio"),
    "navigation_to_session_ratio": ("Cross-Channel Ratios", "ratio"),
}

# Authoritative recognized automation signatures for client User-Agent headers
KNOWN_AUTOMATION_UA_TOKENS: Tuple[str, ...] = (
    "headlesschrome",
    "phantomjs",
    "selenium",
    "puppeteer",
    "automated script",
    "bot script",
    "bot/",
)


class BehaviorEvidenceService:
    """
    Evaluates multi-signal behavioral evidence and generates comprehensive session audit reports.
    """

    def analyze_session_api_calls(self, session_id: str) -> SessionApiCallsResponse:
        """
        Analyzes and summarizes API call telemetry for both HUMAN and BOT sessions.
        Never fabricates calls; preserves actual observed timestamps, endpoints, and status codes.
        """
        raw_reqs = session_service.get_session_api_requests(session_id)
        session = session_service.get_session(session_id) or {}

        # Sort strictly chronologically by client timestamp (fallback server timestamp), then sequence_number
        sorted_reqs = sorted(
            raw_reqs,
            key=lambda x: (
                x.get("client_timestamp") or x.get("server_timestamp") or 0,
                x.get("sequence_number") or 0,
            ),
        )

        records: List[SessionApiCallRecord] = []
        for r in sorted_reqs:
            records.append(
                SessionApiCallRecord(
                    session_id=session_id,
                    request_id=r.get("request_id", 0),
                    sequence_number=r.get("sequence_number", 0),
                    endpoint=r.get("endpoint", "/api"),
                    http_method=r.get("http_method", "GET"),
                    status_code=r.get("status_code", 200),
                    response_time_ms=float(r.get("response_time_ms", 0.0)),
                    request_size_bytes=int(r.get("request_size_bytes") or 0),
                    response_size_bytes=int(r.get("response_size_bytes") or 0),
                    param_keys=r.get("param_keys") or [],
                    payload_keys=r.get("payload_keys") or [],
                    timestamp=r.get("timestamp") or datetime.now(timezone.utc).isoformat(),
                    client_timestamp=r.get("client_timestamp"),
                    server_timestamp=r.get("server_timestamp"),
                )
            )

        total_calls = len(records)
        if total_calls == 0:
            analysis = SessionApiAnalysis(
                total_calls=0,
                call_rate_per_sec=0.0,
                burst_count_250ms=0,
                rapid_burst_count_100ms=0,
                min_interval_ms=None,
                mean_interval_ms=None,
                unique_endpoints_count=0,
                endpoint_frequencies={},
                status_code_distribution={},
                suspicious_patterns=[],
                human_like_patterns=[],
            )
            return SessionApiCallsResponse(
                session_id=session_id,
                total_calls=0,
                records=[],
                analysis=analysis,
            )

        # 1. Compute intervals between consecutive API calls
        intervals_ms: List[float] = []
        timestamps: List[int] = []
        for rec in records:
            ts = rec.client_timestamp or rec.server_timestamp
            if ts:
                timestamps.append(ts)

        if len(timestamps) > 1:
            for i in range(len(timestamps) - 1):
                delta = float(timestamps[i + 1] - timestamps[i])
                if delta >= 0:
                    intervals_ms.append(delta)

        burst_250 = sum(1 for iv in intervals_ms if iv < 250.0)
        rapid_100 = sum(1 for iv in intervals_ms if iv < 100.0)
        min_iv = min(intervals_ms) if intervals_ms else None
        mean_iv = (sum(intervals_ms) / len(intervals_ms)) if intervals_ms else None

        # 2. Endpoint and status distribution
        endpoint_freq: Dict[str, int] = {}
        status_dist: Dict[str, int] = {}
        for rec in records:
            endpoint_freq[rec.endpoint] = endpoint_freq.get(rec.endpoint, 0) + 1
            status_dist[str(rec.status_code)] = status_dist.get(str(rec.status_code), 0) + 1

        # 3. Call rate calculation
        span_ms = (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 1000
        span_sec = max(1.0, span_ms / 1000.0)
        call_rate = round(total_calls / span_sec, 3)

        # 4. API calls are supporting telemetry only; do not emit human/automated behavior claims
        suspicious: List[str] = []
        human_like: List[str] = []

        analysis = SessionApiAnalysis(
            total_calls=total_calls,
            call_rate_per_sec=call_rate,
            burst_count_250ms=burst_250,
            rapid_burst_count_100ms=rapid_100,
            min_interval_ms=round(min_iv, 2) if min_iv is not None else None,
            mean_interval_ms=round(mean_iv, 2) if mean_iv is not None else None,
            unique_endpoints_count=len(endpoint_freq),
            endpoint_frequencies=endpoint_freq,
            status_code_distribution=status_dist,
            suspicious_patterns=suspicious,
            human_like_patterns=human_like,
        )

        return SessionApiCallsResponse(
            session_id=session_id,
            total_calls=total_calls,
            records=records,
            analysis=analysis,
        )

    def get_session_features(self, session_id: str) -> SessionFeaturesResponse:
        """
        Retrieves all 76 calculated behavioral features for the session.
        Categorizes each feature, marks whether actively used by the current model,
        and cleanly flags unavailable features as null/Unavailable rather than 0.0.
        """
        features_dict = session_service.get_session_features(session_id) or {}
        events = session_service.get_session_events(session_id) or []

        # Count event types to determine true availability
        mouse_count = sum(1 for e in events if e.get("event_type") == "mouse_move")
        click_count = sum(1 for e in events if e.get("event_type") == "mouse_click")
        key_count = sum(1 for e in events if e.get("event_type") == "key_meta")
        scroll_count = sum(1 for e in events if e.get("event_type") == "scroll")
        nav_count = sum(1 for e in events if e.get("event_type") == "navigation")
        vis_count = sum(1 for e in events if e.get("event_type") == "visibility")

        active_mod = ml_inference_service.active_model
        if active_mod == "experiment_b":
            model_used_set = set(ml_inference_service._ordered_features_b)
        else:
            model_used_set = set(ml_inference_service._ordered_features)

        feature_items: List[SessionFeatureItem] = []
        features_by_cat: Dict[str, List[SessionFeatureItem]] = {}

        for col in FEATURE_COLUMNS:
            cat, unit = FEATURE_CATEGORIES.get(col, ("Behavioral Dynamics", None))
            desc = FEATURE_DESCRIPTIONS.get(col, f"Observed behavioral metric: {col}")
            is_model_used = col in model_used_set

            # Assess genuine channel availability to avoid presenting missing signals as 0.0
            is_avail = True
            if cat == "Mouse Dynamics" and mouse_count == 0:
                is_avail = False
            elif cat == "Click Dynamics" and click_count == 0:
                is_avail = False
            elif cat == "Keystroke Dynamics" and key_count == 0:
                is_avail = False
            elif cat == "Scroll Patterns" and scroll_count == 0:
                is_avail = False
            elif cat == "Navigation & Routing" and nav_count == 0:
                is_avail = False
            elif cat == "Visibility & Focus" and vis_count == 0:
                is_avail = False
            elif len(events) == 0:
                is_avail = False

            raw_val = features_dict.get(col)
            clean_val: Optional[float] = None
            if is_avail and raw_val is not None:
                if not (math.isnan(raw_val) or math.isinf(raw_val)):
                    clean_val = round(float(raw_val), 4)
                else:
                    is_avail = False
            else:
                is_avail = False
                clean_val = None

            item = SessionFeatureItem(
                key=col,
                label=col.replace("_", " ").title(),
                category=cat,
                value=clean_val,
                is_available=is_avail,
                is_model_used=is_model_used,
                description=desc,
                unit=unit,
            )
            feature_items.append(item)
            if cat not in features_by_cat:
                features_by_cat[cat] = []
            features_by_cat[cat].append(item)

        available_count = sum(1 for f in feature_items if f.is_available)

        return SessionFeaturesResponse(
            session_id=session_id,
            active_model=active_mod,
            total_features_count=len(feature_items),
            available_features_count=available_count,
            features=feature_items,
            features_by_category=features_by_cat,
        )

    def evaluate_multi_signal_classification(
        self, session_id: str
    ) -> Dict[str, Any]:
        """
        Fuses multi-channel behavioral evidence across mouse, click, scroll, keystroke,
        navigation, session timing, and API consumption dynamics into an explainable
        HUMAN, BOT, or UNCERTAIN determination.
        """
        session = session_service.get_session(session_id) or {}
        events = session_service.get_session_events(session_id) or []
        features_dict = session_service.get_session_features(session_id) or {}
        api_analysis_res = self.analyze_session_api_calls(session_id)
        api_analysis = api_analysis_res.analysis

        total_events = len(events)
        total_api_calls = api_analysis.total_calls

        # 1. Base Model Inference Evaluation
        ml_pred = session_service.get_session_prediction(session_id)
        active_mod = ml_inference_service.active_model
        prob_auto = None
        prob_human = None

        if ml_pred and ml_pred.get("status") == "success":
            prob_auto = float(ml_pred["probability_automated"])
            prob_human = float(ml_pred.get("probability_human", 1.0 - prob_auto))
            model_status = "available"
            model_note = ml_pred.get("demonstration_note", "Evaluated via active model inference.")
        else:
            model_status = "insufficient_telemetry" if total_events < 5 else "unavailable"
            model_note = "Model prediction unavailable due to insufficient telemetry (<5 events)." if total_events < 5 else "Model prediction unready."

        # 2. Multi-Signal Channel Anomaly Evaluations [0.0 - 1.0]

        # Check for explicit automation signatures in User-Agent
        user_agent = str(session.get("user_agent", ""))
        ua = user_agent.lower()
        ua_bot_detected = any(k in ua for k in KNOWN_AUTOMATION_UA_TOKENS)

        # Count event types across channels
        mouse_count = sum(1 for e in events if e.get("event_type") == "mouse_move")
        click_count = sum(1 for e in events if e.get("event_type") == "mouse_click")
        scroll_count = sum(1 for e in events if e.get("event_type") == "scroll")
        key_count = sum(1 for e in events if e.get("event_type") == "key_meta")
        nav_count = sum(1 for e in events if e.get("event_type") == "navigation")

        # Motor Kinematics Analysis
        straightness = float(features_dict.get("mouse_path_straightness") or 0.0)
        vel_mean = float(features_dict.get("mouse_mean_velocity") or 0.0)
        vel_std = float(features_dict.get("mouse_std_velocity") or 0.0)
        pause_count = float(features_dict.get("mouse_pause_count") or 0.0)
        dir_change_rate = float(features_dict.get("mouse_direction_change_rate") or 0.0)
        click_std_iv = float(features_dict.get("std_click_interval_ms") or 0.0)
        scroll_dir_changes = float(features_dict.get("scroll_direction_change_count") or 0.0)

        # Detect organic human motion vs robotic trajectory
        has_natural_mouse = (mouse_count >= 8 and 0.001 <= straightness <= 0.97 and vel_std >= 0.03)
        has_robotic_mouse = (mouse_count >= 12 and (straightness >= 0.99 or (straightness >= 0.95 and vel_std < 0.01)))

        rapid_api_bursts = api_analysis.rapid_burst_count_100ms
        burst_250 = api_analysis.burst_count_250ms
        events_per_sec = float(features_dict.get("events_per_second") or 0.0)
        api_rate = api_analysis.call_rate_per_sec

        # Continuous motor complexity factor [0.0 - 1.0]: higher when trajectory has varied velocity, curvature, pauses, and multi-channel events
        vel_cv = min(2.0, vel_std / max(1.0, vel_mean)) if mouse_count >= 2 else 0.0
        curvature_term = max(0.0, min(1.0, 1.0 - straightness)) if mouse_count >= 3 else 0.0
        richness_term = min(
            1.0,
            0.35 * min(1.0, mouse_count / 300.0)
            + 0.25 * min(1.0, pause_count / 25.0)
            + 0.20 * min(1.0, (click_count + scroll_count + key_count) / 30.0)
            + 0.20 * min(1.0, dir_change_rate / 10.0),
        )
        organic_index = min(1.0, 0.40 * (vel_cv / 2.0) + 0.30 * curvature_term + 0.30 * richness_term)

        # Channel A: Browser Motor Dynamics Score (continuous, evidence-derived)
        if total_events < 5:
            # Insufficient browser telemetry: keep in uncertainty spectrum rather than assuming low risk
            browser_score = round(0.35 + min(0.10, (4 - total_events) * 0.025), 3)
        elif has_robotic_mouse:
            robotic_severity = min(1.0, 0.50 * max(0.0, straightness - 0.90) * 10.0 + 0.50 * max(0.0, 1.0 - vel_cv))
            raw_robo = 0.78 + 0.18 * robotic_severity
            browser_score = round(max(prob_auto, raw_robo) if prob_auto is not None else raw_robo, 3)
        elif has_natural_mouse:
            # Continuous low-to-moderate browser score reflecting each session's actual motor richness & curvature
            kinematic_browser = 0.24 - 0.18 * organic_index
            if prob_auto is not None and prob_auto < 0.50:
                browser_score = round(0.5 * prob_auto + 0.5 * kinematic_browser, 3)
            else:
                browser_score = round(kinematic_browser, 3)
        elif mouse_count < 20 and rapid_api_bursts == 0 and burst_250 == 0:
            # Sparse/short interaction (<20 mouse events) without robotic signature
            sparsity_factor = 1.0 - min(1.0, total_events / 30.0)
            browser_score = round(0.20 + 0.16 * sparsity_factor + 0.06 * (1.0 - organic_index), 3)
        elif prob_auto is not None:
            browser_score = round(0.75 * prob_auto + 0.25 * (1.0 - organic_index), 3)
        else:
            browser_score = round(0.28 + 0.15 * (1.0 - organic_index), 3)

        # Channel B: Frequency & Burstiness Score (continuous)
        if rapid_api_bursts > 0 or burst_250 >= 3:
            freq_score = min(1.0, 0.45 + 0.15 * rapid_api_bursts + 0.06 * burst_250 + min(0.15, api_rate / 40.0))
        elif api_rate > 5.0 or events_per_sec > 100.0:
            freq_score = min(0.95, 0.65 + min(0.25, max(0.0, api_rate - 5.0) / 40.0 + max(0.0, events_per_sec - 100.0) / 200.0))
        elif api_rate > 2.0:
            freq_score = min(0.60, 0.30 + 0.08 * (api_rate - 2.0) + 0.04 * burst_250)
        else:
            freq_score = round(
                min(0.28, 0.03 + 0.05 * api_rate + 0.05 * burst_250 + 0.002 * min(60.0, events_per_sec)),
                3,
            )

        # Channel C: API Anomaly Score (continuous)
        if total_api_calls == 0:
            api_score = 0.05
        else:
            err_count = sum(v for k, v in api_analysis.status_code_distribution.items() if int(k) >= 400)
            err_ratio = err_count / total_api_calls
            max_ep_cnt = max(api_analysis.endpoint_frequencies.values()) if api_analysis.endpoint_frequencies else 0
            ep_concentration = max_ep_cnt / total_api_calls
            repeated_ep = any(cnt >= 3 and (cnt / total_api_calls) > 0.60 for cnt in api_analysis.endpoint_frequencies.values())

            api_anomaly_accum = 0.04 + 0.04 * min(1.0, ep_concentration)
            if repeated_ep:
                api_anomaly_accum += 0.25 + 0.15 * max(0.0, ep_concentration - 0.60)
            elif total_api_calls >= 3 and ep_concentration > 0.50:
                api_anomaly_accum += 0.12 * (ep_concentration - 0.50)

            api_anomaly_accum += 0.30 * err_ratio + (0.10 if err_ratio > 0.30 else 0.0)
            if rapid_api_bursts > 0:
                api_anomaly_accum += min(0.40, 0.25 + 0.05 * rapid_api_bursts)
            elif api_analysis.mean_interval_ms is not None and api_analysis.mean_interval_ms < 500.0:
                api_anomaly_accum += 0.12 * (1.0 - api_analysis.mean_interval_ms / 500.0)

            api_score = round(min(1.0, api_anomaly_accum), 3)

        # Channel D: API Structural Complexity Score (continuous)
        if total_api_calls == 0:
            api_struct_score = 0.05
        else:
            bare_calls = sum(1 for r in api_analysis_res.records if not r.param_keys and not r.payload_keys)
            bare_ratio = bare_calls / total_api_calls
            ep_diversity = api_analysis.unique_endpoints_count / total_api_calls
            if bare_calls == total_api_calls and total_api_calls >= 3:
                api_struct_score = round(0.26 + 0.06 * (1.0 - ep_diversity), 3)
            else:
                api_struct_score = round(0.05 + 0.12 * bare_ratio + 0.04 * (1.0 - ep_diversity), 3)

        # Channel E: Sequence & Navigation Transition Score (continuous)
        mean_dwell = float(features_dict.get("mean_page_dwell_ms") or 2000.0)
        nav_feature_count = float(features_dict.get("navigation_count") or 0.0)
        click_to_nav = float(features_dict.get("click_to_navigation_ratio") or 1.0)
        route_rep_ratio = float(features_dict.get("route_repetition_ratio") or 0.0)

        if nav_feature_count >= 2 and mean_dwell < 500.0:
            seq_score = round(min(0.90, 0.70 + 0.04 * min(5.0, nav_feature_count - 1.0) + 0.05 * route_rep_ratio), 3)
        elif nav_feature_count >= 2 and click_count == 0:
            seq_score = round(min(0.78, 0.56 + 0.04 * min(5.0, nav_feature_count - 1.0) + 0.06 * route_rep_ratio), 3)
        elif nav_feature_count > 0 and click_to_nav < 0.2:
            seq_score = round(0.36 + 0.10 * (1.0 - click_to_nav / 0.2), 3)
        else:
            dwell_risk = 0.04 * max(0.0, min(1.0, (2500.0 - mean_dwell) / 2500.0)) if nav_feature_count > 0 else 0.02
            click_bal = 0.04 * max(0.0, 1.0 - min(1.0, (click_count + scroll_dir_changes + (1.0 if click_std_iv > 50 else 0.0)) / 10.0))
            seq_score = round(0.04 + dwell_risk + click_bal + 0.06 * route_rep_ratio, 3)

        # Channel F: Cross-Layer Discordance
        cross_disc = 0.05
        if total_api_calls >= 2 and total_events < 5:
            cross_disc = 0.85  # Decoupled headless traffic
        elif total_events >= 50 and total_api_calls == 0 and mean_dwell > 5000:
            cross_disc = round(0.25 + min(0.15, (total_events - 50) / 500.0), 3)
        elif total_api_calls > 0 and total_events > 0:
            if ua_bot_detected or (has_robotic_mouse and rapid_api_bursts > 0):
                cross_disc = round(0.5 * (browser_score + api_score), 3)
            else:
                cross_disc = round(abs(browser_score - api_score) * 0.25, 3)

        # 3. Multi-Signal Score Fusion & Policy Decision (weights and thresholds preserved)
        base_integrity = (
            0.35 * browser_score
            + 0.25 * api_score
            + 0.20 * seq_score
            + 0.10 * api_struct_score
            + 0.10 * freq_score
        )
        if ua_bot_detected:
            base_integrity = max(base_integrity, 0.72 + 0.20 * browser_score + 0.06 * api_score)
        elif has_robotic_mouse:
            base_integrity = max(base_integrity, 0.71 + 0.14 * browser_score + 0.08 * max(api_score, freq_score))
        elif cross_disc >= 0.70 and (rapid_api_bursts > 0 or burst_250 >= 2 or api_score >= 0.40):
            base_integrity = max(base_integrity, 0.71 + 0.14 * api_score + 0.05 * freq_score)
        elif total_events < 5:
            # Insufficient telemetry (<5 UI events): enforce CHALLENGE band [0.35, 0.69] rather than ALLOW
            insufficiency_floor = 0.38 + 0.02 * (4 - total_events) + 0.02 * min(3, total_api_calls)
            base_integrity = min(0.68, max(base_integrity, insufficiency_floor))
        elif cross_disc >= 0.60 or rapid_api_bursts > 0:
            base_integrity = max(base_integrity, 0.35)

        integrity_score = round(min(1.0, base_integrity), 3)

        if integrity_score >= 0.70:
            decision_action = "BLOCK"
            reason = f"Elevated behavioral integrity score ({integrity_score:.3f}) exceeding risk threshold."
        elif total_events < 5:
            decision_action = "CHALLENGE"
            reason = f"Insufficient behavioral telemetry ({total_events} UI event(s)) — uncertainty preserved ({integrity_score:.3f})."
        elif integrity_score >= 0.35:
            decision_action = "CHALLENGE"
            reason = f"Indeterminate risk spectrum ({integrity_score:.3f}): mixed behavioral signals detected."
        else:
            decision_action = "ALLOW"
            reason = f"Normal correlated behavioral dynamics ({integrity_score:.3f})."

        # 4. Authoritative Primary Classification from Recorded Execution Scenario (never inferred)
        raw_scenario = str(session.get("execution_scenario") or "").strip()
        raw_mode = str(session.get("collection_mode") or "").strip().upper()
        if raw_mode == "HUMAN" or raw_scenario.lower() == "manual session":
            classification = "HUMAN"
            execution_scenario = raw_scenario or "Manual Session"
        elif raw_mode == "AUTOMATED" or raw_scenario.lower() in ("synthetic bot", "automated"):
            classification = "AUTOMATED"
            execution_scenario = raw_scenario or "Synthetic Bot"
        else:
            classification = "UNKNOWN"
            execution_scenario = raw_scenario or "Unknown"

        # 5. Compile Evidence Observations
        main_reasons: List[str] = [reason]
        human_obs: List[str] = []
        suspicious_obs: List[str] = []
        limitations: List[str] = []

        # Populate browser observations strictly from verified recorded UI telemetry
        vel_std = features_dict.get("mouse_std_velocity", 0.0)
        if mouse_count >= 2 and vel_std is not None and vel_std > 0.03:
            human_obs.append(f"Natural motor velocity variance observed (dispersion: {vel_std:.3f} px/ms).")

        straightness = features_dict.get("mouse_path_straightness", 0.0)
        if mouse_count >= 3 and straightness is not None and 0.05 <= straightness <= 0.97:
            human_obs.append(f"Organic curvilinear pointer trajectories (path straightness: {straightness:.3f}).")

        if click_count > 0:
            human_obs.append(f"Verified intentional click interaction ({click_count} click(s) registered).")

        if scroll_count > 0:
            human_obs.append(f"Natural reading scroll dynamics ({scroll_count} scroll event(s) observed).")

        if key_count > 0:
            typing_speed = float(features_dict.get("typing_speed") or 0.0)
            human_obs.append(f"Physical keystroke cadence registered ({key_count} key events, {typing_speed:.1f} cps).")

        # Populate anomaly observations strictly from verified recorded UI/UA telemetry (API calls remain supporting telemetry only)
        user_agent = str(session.get("user_agent", ""))
        if ua_bot_detected:
            suspicious_obs.append(f"Automated client signature detected in User-Agent header: '{user_agent[:60]}'.")

        if (mouse_count >= 5 and straightness is not None and vel_std is not None and straightness >= 0.98 and vel_std < 0.02) or has_robotic_mouse:
            suspicious_obs.append("Unnatural robotic pointer traversal: near-perfect linear movement with negligible speed variance.")

        if cross_disc >= 0.60:
            suspicious_obs.append(f"Cross-layer telemetry decoupling: high divergence between browser interactions and backend requests (discordance: {cross_disc:.3f}).")

        # Populate limitations and missing signals
        if total_events < 5:
            limitations.append(f"Short session duration with insufficient telemetry sample size ({total_events} raw events).")
        if mouse_count == 0:
            limitations.append("Mouse trajectory dynamics unavailable: zero cursor movement events captured.")
        if key_count == 0:
            limitations.append("Keystroke dynamics unavailable: zero text input or key interaction occurred.")
        if scroll_count == 0:
            limitations.append("Scroll dynamics unavailable: zero document scrolling events occurred.")
        if total_api_calls == 0:
            limitations.append("Backend API telemetry unavailable: no application API calls logged for this session.")

        multi_signals = {
            "browser_score": round(browser_score, 3),
            "api_anomaly_score": round(api_score, 3),
            "api_structure_score": round(api_struct_score, 3),
            "sequence_score": round(seq_score, 3),
            "frequency_score": round(freq_score, 3),
            "cross_layer_discordance": round(cross_disc, 3),
        }

        model_output_summary = {
            "active_model": active_mod,
            "status": model_status,
            "model_version": ml_inference_service.model_version,
            "predicted_class": ml_pred.get("predicted_class") if ml_pred else None,
            "probability_human": prob_human,
            "probability_automated": prob_auto,
            "decision_threshold": ml_pred.get("decision_threshold", 0.50) if ml_pred else 0.50,
            "explanation_note": model_note,
        }

        evidence_summary = SessionEvidenceSummary(
            mouse_evidence={
                "events_count": mouse_count,
                "mean_velocity": features_dict.get("mouse_mean_velocity"),
                "std_velocity": features_dict.get("mouse_std_velocity"),
                "path_straightness": features_dict.get("mouse_path_straightness"),
                "pause_count": features_dict.get("mouse_pause_count"),
            },
            click_evidence={
                "click_count": int(click_count),
                "click_rate": features_dict.get("click_rate"),
                "mean_interval_ms": features_dict.get("mean_click_interval_ms"),
                "std_interval_ms": features_dict.get("std_click_interval_ms"),
            },
            scroll_evidence={
                "scroll_count": int(scroll_count),
                "total_distance": features_dict.get("total_scroll_distance"),
                "burst_count": features_dict.get("scroll_burst_count"),
            },
            keyboard_evidence={
                "key_count": int(key_count),
                "typing_speed": features_dict.get("typing_speed"),
                "mean_dwell_ms": features_dict.get("mean_dwell_ms"),
                "mean_flight_ms": features_dict.get("mean_flight_ms"),
            },
            navigation_evidence={
                "navigation_count": int(nav_count),
                "unique_routes": int(features_dict.get("unique_route_count", 0)),
                "mean_page_dwell_ms": features_dict.get("mean_page_dwell_ms"),
            },
            api_evidence={
                "total_calls": total_api_calls,
                "call_rate_per_sec": api_analysis.call_rate_per_sec,
                "burst_count_250ms": api_analysis.burst_count_250ms,
                "rapid_burst_count_100ms": api_analysis.rapid_burst_count_100ms,
                "unique_endpoints": api_analysis.unique_endpoints_count,
            },
        )

        return {
            "session_id": session_id,
            "execution_scenario": execution_scenario,
            "classification": classification,
            "behavioral_integrity_score": integrity_score,
            "decision": decision_action,
            "decision_reason": reason,
            "model_output": model_output_summary,
            "multi_signal_scores": multi_signals,
            "behavioral_evidence": evidence_summary,
            "main_reasons": main_reasons,
            "human_like_observations": human_obs,
            "suspicious_observations": suspicious_obs,
            "unavailable_signals_and_limitations": limitations,
        }

    def generate_session_report(self, session_id: str) -> SessionReportResponse:
        """
        Generates a complete, separate per-session report containing all required sections.
        """
        now_str = datetime.now(timezone.utc).isoformat()
        eval_data = self.evaluate_multi_signal_classification(session_id)
        api_calls_res = self.analyze_session_api_calls(session_id)
        features_res = self.get_session_features(session_id)

        return SessionReportResponse(
            session_id=session_id,
            generated_at=now_str,
            execution_scenario=eval_data["execution_scenario"],
            classification=eval_data["classification"],
            behavioral_integrity_score=eval_data["behavioral_integrity_score"],
            decision=eval_data["decision"],
            decision_reason=eval_data["decision_reason"],
            model_output=eval_data["model_output"],
            multi_signal_scores=eval_data["multi_signal_scores"],
            behavioral_evidence=eval_data["behavioral_evidence"],
            features=features_res.features,
            api_calls=api_calls_res,
            main_reasons=eval_data["main_reasons"],
            human_like_observations=eval_data["human_like_observations"],
            suspicious_observations=eval_data["suspicious_observations"],
            unavailable_signals_and_limitations=eval_data["unavailable_signals_and_limitations"],
        )

    def generate_session_report_pdf(self, report: SessionReportResponse) -> bytes:
        """
        Generates a cleanly formatted PDF audit report for an individual session.
        """
        from io import BytesIO
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

        buf = BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=letter,
            leftMargin=0.55 * inch,
            rightMargin=0.55 * inch,
            topMargin=0.55 * inch,
            bottomMargin=0.55 * inch,
            title=f"CrossTrace Session Report - {report.session_id}",
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Heading1"],
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#1e1b4b"),
            spaceAfter=4,
        )
        section_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#4c1d95"),
            spaceBefore=10,
            spaceAfter=6,
        )
        cell_style = ParagraphStyle(
            "TableCell",
            parent=styles["Normal"],
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#1e293b"),
        )
        header_cell_style = ParagraphStyle(
            "TableHeaderCell",
            parent=styles["Normal"],
            fontSize=8.5,
            leading=11,
            fontName="Helvetica-Bold",
            textColor=colors.white,
        )

        elements = [
            Paragraph("CrossTrace Session Audit Report", title_style),
            Paragraph(
                f"Session ID: <b>{report.session_id}</b> &nbsp;|&nbsp; Generated: {report.generated_at}",
                ParagraphStyle("SubTitle", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#475569"), spaceAfter=10),
            ),
        ]

        # 1. Session Summary
        elements.append(Paragraph("1. Session Overview", section_style))
        summary_rows = [
            [Paragraph("Field", header_cell_style), Paragraph("Value", header_cell_style)],
            [Paragraph("Session ID", cell_style), Paragraph(report.session_id, cell_style)],
            [Paragraph("Execution Scenario", cell_style), Paragraph(report.execution_scenario, cell_style)],
            [Paragraph("Primary Classification", cell_style), Paragraph(f"<b>{report.classification}</b>", cell_style)],
            [Paragraph("Integrity Score", cell_style), Paragraph(f"{report.behavioral_integrity_score:.3f}", cell_style)],
            [Paragraph("Policy Decision", cell_style), Paragraph(report.decision, cell_style)],
        ]
        summary_tbl = Table(summary_rows, colWidths=[2.0 * inch, 5.4 * inch], repeatRows=1)
        summary_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4c1d95")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        elements.append(summary_tbl)

        # 2. Scores & Explanations
        elements.append(Paragraph("2. Behavioral Scores & Score Explanations", section_style))
        ms = report.multi_signal_scores
        score_rows = [
            [Paragraph("Score Name", header_cell_style), Paragraph("Value", header_cell_style), Paragraph("Explanation", header_cell_style)],
            [Paragraph("Integrity Score", cell_style), Paragraph(f"{report.behavioral_integrity_score:.3f}", cell_style), Paragraph("Overall behavioral risk score from 0 to 1; higher values indicate greater risk.", cell_style)],
            [Paragraph("Browser Motor", cell_style), Paragraph(f"{ms.get('browser_score', 0.0):.3f}", cell_style), Paragraph("Measures unusual mouse movement and interaction patterns.", cell_style)],
            [Paragraph("API Anomaly", cell_style), Paragraph(f"{ms.get('api_anomaly_score', 0.0):.3f}", cell_style), Paragraph("Measures unusual API request behavior.", cell_style)],
            [Paragraph("Navigation Sequence", cell_style), Paragraph(f"{ms.get('sequence_score', 0.0):.3f}", cell_style), Paragraph("Measures unusual page-navigation patterns.", cell_style)],
            [Paragraph("Call Structure", cell_style), Paragraph(f"{ms.get('api_structure_score', 0.0):.3f}", cell_style), Paragraph("Measures unusual API call sequences and structure.", cell_style)],
            [Paragraph("Burst Frequency", cell_style), Paragraph(f"{ms.get('frequency_score', 0.0):.3f}", cell_style), Paragraph("Measures how frequently API requests occur in short intervals.", cell_style)],
            [Paragraph("Discordance", cell_style), Paragraph(f"{ms.get('cross_layer_discordance', 0.0):.3f}", cell_style), Paragraph("Measures disagreement between browser and API behavior.", cell_style)],
            [Paragraph("Risk Score", cell_style), Paragraph(f"{report.behavioral_integrity_score:.3f}", cell_style), Paragraph("Combined risk value used by the existing policy decision.", cell_style)],
        ]
        if report.model_output.get("status") == "available" and report.model_output.get("probability_automated") is not None:
            p_auto = float(report.model_output["probability_automated"])
            score_rows.append([
                Paragraph("Model Score", cell_style),
                Paragraph(f"{p_auto:.4f}", cell_style),
                Paragraph("Raw output from the ML model; not a calibrated probability.", cell_style),
            ])
        score_tbl = Table(score_rows, colWidths=[1.6 * inch, 0.8 * inch, 5.0 * inch], repeatRows=1)
        score_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        elements.append(score_tbl)

        # 3. API Call Summary & Records
        elements.append(Paragraph("3. API Call Telemetry Summary", section_style))
        api_an = report.api_calls.analysis
        api_summary_text = (
            f"Total Calls: <b>{report.api_calls.total_calls}</b> &nbsp;|&nbsp; "
            f"Call Rate: <b>{api_an.call_rate_per_sec:.2f} calls/s</b> &nbsp;|&nbsp; "
            f"Bursts (&lt;250ms): <b>{api_an.burst_count_250ms}</b> &nbsp;|&nbsp; "
            f"Rapid Bursts (&lt;100ms): <b>{api_an.rapid_burst_count_100ms}</b> &nbsp;|&nbsp; "
            f"Unique Endpoints: <b>{api_an.unique_endpoints_count}</b>"
        )
        elements.append(Paragraph(api_summary_text, ParagraphStyle("ApiSummary", parent=cell_style, spaceAfter=6)))

        if report.api_calls.records:
            api_rows = [[
                Paragraph("#", header_cell_style),
                Paragraph("Method", header_cell_style),
                Paragraph("Endpoint", header_cell_style),
                Paragraph("Status", header_cell_style),
                Paragraph("Duration", header_cell_style),
                Paragraph("Timestamp", header_cell_style),
            ]]
            for rec in report.api_calls.records[:40]:
                api_rows.append([
                    Paragraph(str(rec.sequence_number), cell_style),
                    Paragraph(rec.http_method, cell_style),
                    Paragraph(rec.endpoint, cell_style),
                    Paragraph(str(rec.status_code), cell_style),
                    Paragraph(f"{rec.response_time_ms:.1f} ms", cell_style),
                    Paragraph(str(rec.timestamp), cell_style),
                ])
            api_tbl = Table(api_rows, colWidths=[0.4 * inch, 0.7 * inch, 2.3 * inch, 0.6 * inch, 0.85 * inch, 2.55 * inch], repeatRows=1)
            api_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]))
            elements.append(api_tbl)
        else:
            elements.append(Paragraph("No API calls recorded for this session.", cell_style))

        # 4. Available Behavioral Metrics
        elements.append(Paragraph("4. Available Behavioral Metrics", section_style))
        avail_feats = [f for f in report.features if f.is_available and f.value is not None]
        if avail_feats:
            feat_rows = [[
                Paragraph("Metric", header_cell_style),
                Paragraph("Category", header_cell_style),
                Paragraph("Value", header_cell_style),
                Paragraph("Unit", header_cell_style),
            ]]
            for feat in avail_feats:
                feat_rows.append([
                    Paragraph(feat.key, cell_style),
                    Paragraph(feat.category, cell_style),
                    Paragraph(f"{feat.value:.4f}", cell_style),
                    Paragraph(feat.unit or "-", cell_style),
                ])
            feat_tbl = Table(feat_rows, colWidths=[2.7 * inch, 1.9 * inch, 1.5 * inch, 1.3 * inch], repeatRows=1)
            feat_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]))
            elements.append(feat_tbl)
        else:
            elements.append(Paragraph("No behavioral metrics available from recorded telemetry.", cell_style))

        doc.build(elements)
        return buf.getvalue()


# Singleton instance
behavior_evidence_service = BehaviorEvidenceService()
