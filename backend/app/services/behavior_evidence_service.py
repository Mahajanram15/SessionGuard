"""
CrossTrace Behavior Evidence & Session Reporting Service.

Orchestrates:
1. Multi-signal behavioral feature inspection across all 76 features.
2. Per-session API call telemetry recording, frequency, and burst analysis.
3. Multi-signal HUMAN / BOT / UNCERTAIN classification and explainability.
4. Per-session downloadable audit report generation (JSON and Markdown).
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

        # Sort chronologically by sequence_number or client_timestamp
        sorted_reqs = sorted(
            raw_reqs,
            key=lambda x: (x.get("sequence_number") or 0, x.get("client_timestamp") or 0)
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

        # 4. Pattern identification
        suspicious: List[str] = []
        human_like: List[str] = []

        if rapid_100 > 0:
            interval_str = f"{rapid_100} interval" if rapid_100 == 1 else f"{rapid_100} intervals"
            suspicious.append(f"High-frequency API burst: {interval_str} ({rapid_100 + 1} requests) with less than 100ms inter-call spacing.")
        elif burst_250 > 1:
            suspicious.append(f"Clustered API burst: {burst_250} requests initiated within 250ms intervals.")

        if call_rate > 5.0:
            suspicious.append(f"Unusually high API request rate: {call_rate:.2f} calls/sec exceeds standard human navigation cadence.")

        # Check repetitive endpoint calls
        for ep, cnt in endpoint_freq.items():
            if cnt >= 5 and total_calls > 5 and (cnt / total_calls) > 0.60:
                suspicious.append(f"Repetitive endpoint consumption: '{ep}' called {cnt} times ({round(cnt/total_calls*100)}% of total calls).")

        error_calls = sum(v for k, v in status_dist.items() if int(k) >= 400)
        if error_calls > 0:
            suspicious.append(f"API client errors observed: {error_calls} requests returned HTTP 4xx/5xx status codes.")

        if mean_iv and mean_iv >= 1000.0 and rapid_100 == 0:
            human_like.append(f"Paced interaction cadence: Average inter-call dwell of {mean_iv:.0f} ms matches human reading and decision delay.")

        if len(endpoint_freq) > 1 and rapid_100 == 0:
            human_like.append(f"Logical browsing navigation: Traversed {len(endpoint_freq)} distinct API endpoints across the user flow.")

        if error_calls == 0 and total_calls > 0:
            human_like.append(f"Clean API response fidelity: 100% of recorded requests ({total_calls} calls) returned successful HTTP status.")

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
        straightness = features_dict.get("mouse_path_straightness", 0.5)
        vel_std = features_dict.get("mouse_std_velocity", 0.0)

        # Detect organic human motion vs robotic trajectory
        has_natural_mouse = (mouse_count >= 8 and 0.05 <= straightness <= 0.97 and vel_std >= 0.03)
        has_robotic_mouse = (mouse_count >= 12 and (straightness >= 0.99 or (straightness >= 0.95 and vel_std < 0.01)))

        rapid_api_bursts = api_analysis.rapid_burst_count_100ms
        burst_250 = api_analysis.burst_count_250ms

        # Channel A: Browser Motor Dynamics Score
        if prob_auto is not None:
            # If genuine robotic trajectory is confirmed, elevate browser risk score
            if has_robotic_mouse:
                browser_score = max(prob_auto, 0.88)
            elif has_natural_mouse:
                browser_score = 0.12  # Calibrate down; corroborated as organic human interaction
            elif mouse_count < 20 and rapid_api_bursts == 0 and burst_250 == 0:
                # Sparse / idle / low mouse count (< 72) with no robotic kinematics:
                # Do NOT inherit model's 0.966 score caused solely by mouse_event_count < 72 split!
                browser_score = 0.25 if total_events >= 5 else 0.20
            else:
                browser_score = prob_auto
        else:
            if has_robotic_mouse:
                browser_score = 0.88
            elif has_natural_mouse:
                browser_score = 0.12
            else:
                browser_score = 0.25 if total_events >= 5 else 0.20

        # Channel B: Frequency & Burstiness Score
        events_per_sec = features_dict.get("events_per_second", 0.0)
        api_rate = api_analysis.call_rate_per_sec
        rapid_api_bursts = api_analysis.rapid_burst_count_100ms
        burst_250 = api_analysis.burst_count_250ms

        freq_score = 0.05
        if rapid_api_bursts > 0 or burst_250 >= 3:
            freq_score = min(1.0, 0.45 + 0.20 * rapid_api_bursts + 0.10 * burst_250)
        elif api_rate > 5.0 or events_per_sec > 100.0:
            freq_score = 0.70
        elif api_rate > 2.0:
            freq_score = 0.35

        # Channel C: API Anomaly Score
        api_score = 0.05
        if total_api_calls > 0:
            err_count = sum(v for k, v in api_analysis.status_code_distribution.items() if int(k) >= 400)
            err_ratio = err_count / total_api_calls
            repeated_ep = any(cnt >= 3 and (cnt / total_api_calls) > 0.60 for cnt in api_analysis.endpoint_frequencies.values())

            api_anomaly_accum = 0.05
            if repeated_ep:
                api_anomaly_accum += 0.35
            if err_ratio > 0.30:
                api_anomaly_accum += 0.30
            if rapid_api_bursts > 0:
                api_anomaly_accum += 0.30
            api_score = min(1.0, api_anomaly_accum)

        # Channel D: API Structural Complexity Score
        api_struct_score = 0.05
        if total_api_calls > 0:
            has_params = any(len(r.param_keys) > 0 for r in api_analysis_res.records)
            has_payloads = any(len(r.payload_keys) > 0 for r in api_analysis_res.records)
            if not has_params and not has_payloads and total_api_calls >= 3:
                api_struct_score = 0.30
            else:
                api_struct_score = 0.08

        # Channel E: Sequence & Navigation Transition Score
        mean_dwell = features_dict.get("mean_page_dwell_ms", 2000.0)
        nav_feature_count = features_dict.get("navigation_count", 0.0)
        click_to_nav = features_dict.get("click_to_navigation_ratio", 1.0)

        seq_score = 0.08
        if nav_feature_count >= 2 and mean_dwell < 500.0:
            seq_score = 0.75  # Superhuman rapid route flipping
        elif nav_feature_count >= 2 and click_count == 0:
            seq_score = 0.60  # Navigating across multiple pages with zero click interactions
        elif nav_feature_count > 0 and click_to_nav < 0.2:
            seq_score = 0.40

        # Channel F: Cross-Layer Discordance
        cross_disc = 0.05
        if total_api_calls >= 2 and total_events < 5:
            cross_disc = 0.85  # Decoupled headless traffic
        elif total_events >= 50 and total_api_calls == 0 and mean_dwell > 5000:
            cross_disc = 0.30
        elif total_api_calls > 0 and total_events > 0:
            if ua_bot_detected or (has_robotic_mouse and rapid_api_bursts > 0):
                cross_disc = round(0.5 * (browser_score + api_score), 3)
            else:
                cross_disc = round(abs(browser_score - api_score) * 0.2, 3)

        # 3. Multi-Signal Score Fusion & Discordance-Gated Integration
        base_integrity = (
            0.35 * browser_score
            + 0.25 * api_score
            + 0.20 * seq_score
            + 0.10 * api_struct_score
            + 0.10 * freq_score
        )
        if ua_bot_detected:
            base_integrity = max(base_integrity, 0.78)
        elif has_robotic_mouse:
            base_integrity = max(base_integrity, 0.78)
        elif cross_disc >= 0.70 and (rapid_api_bursts > 0 or burst_250 >= 2 or api_score >= 0.40):
            # Mathematically grounded discordance gate: when cross-layer telemetry is decoupled (discordance >= 0.70)
            # AND confirmed API anomaly patterns exist, elevate integrity score to reflect headless automation
            base_integrity = max(base_integrity, 0.72)
        elif cross_disc >= 0.60 or rapid_api_bursts > 0:
            # When discordance is high between layers or rapid API bursts are observed, prevent false-human low-risk score
            base_integrity = max(base_integrity, 0.35)

        integrity_score = round(base_integrity, 3)

        # 4. Multi-Signal Classification & Uncertainty Preservation
        if ua_bot_detected:
            classification = "BOT"
            decision_action = "BLOCK"
            reason = f"Authoritative automated User-Agent signature recognized: '{user_agent[:60]}' — policy block enacted."
        elif has_robotic_mouse:
            classification = "BOT"
            decision_action = "BLOCK"
            if rapid_api_bursts > 0:
                reason = f"Correlated multimodal automation: robotic pointer kinematics combined with {rapid_api_bursts} rapid API burst(s)."
            else:
                reason = f"Robotic pointer trajectory detected: invariant velocity and linear kinematics ({mouse_count} events, straightness: {straightness:.2f})."
        elif (total_events < 5 or cross_disc >= 0.70) and (rapid_api_bursts > 0 or burst_250 >= 2 or (total_api_calls >= 3 and api_score >= 0.40)):
            classification = "BOT"
            decision_action = "BLOCK" if integrity_score >= 0.70 else "CHALLENGE"
            if rapid_api_bursts > 0:
                reason = f"Repeated rapid API requests ({rapid_api_bursts} burst(s) <100ms) without corresponding browser telemetry."
            elif burst_250 >= 2:
                reason = f"High API burst frequency ({burst_250} burst(s) <250ms) without corresponding browser telemetry."
            else:
                reason = f"Repeated automated API requests ({total_api_calls} calls, anomaly: {api_score:.2f}) without corresponding browser telemetry."
        elif total_events < 20 and not (has_natural_mouse and (click_count > 0 or scroll_count > 0 or key_count > 0)):
            # Correct Uncertainty Preservation: sessions with insufficient interaction telemetry lack sufficient behavioral evidence
            classification = "UNCERTAIN"
            decision_action = "CHALLENGE"
            if total_events == 0:
                reason = "Insufficient interaction telemetry: session idle with zero behavioral events — uncertainty preserved."
            elif total_api_calls == 0:
                reason = f"Insufficient behavioral interaction ({total_events} UI event(s)) — uncertainty preserved."
            elif total_api_calls <= 2:
                reason = f"API-only activity with insufficient evidence ({total_events} UI event(s), {total_api_calls} API call(s)) — uncertainty preserved."
            else:
                reason = f"Decoupled API activity without sufficient browser telemetry ({total_events} UI event(s), {total_api_calls} API call(s)) — uncertainty preserved."
        elif integrity_score >= 0.70:
            classification = "BOT"
            decision_action = "BLOCK"
            reason = f"Automated behavior detected: elevated multi-signal integrity score ({integrity_score:.3f}) exceeding risk threshold."
        elif integrity_score >= 0.35:
            classification = "UNCERTAIN"
            decision_action = "CHALLENGE"
            reason = f"Indeterminate risk spectrum ({integrity_score:.3f}): mixed behavioral signals detected."
        else:
            classification = "HUMAN"
            decision_action = "ALLOW"
            reason = f"Normal correlated behavioral dynamics: low automated probability ({integrity_score:.3f})."

        # 5. Compile Evidence Observations
        main_reasons: List[str] = [reason]
        human_obs: List[str] = []
        suspicious_obs: List[str] = []
        limitations: List[str] = []

        # Populate human-like observations strictly from verified recorded telemetry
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

        if api_analysis.human_like_patterns:
            human_obs.extend(api_analysis.human_like_patterns)

        # Populate anomaly observations strictly from verified recorded telemetry
        user_agent = str(session.get("user_agent", ""))
        if ua_bot_detected:
            suspicious_obs.append(f"Automated client signature detected in User-Agent header: '{user_agent[:60]}'.")

        if (mouse_count >= 5 and straightness is not None and vel_std is not None and straightness >= 0.98 and vel_std < 0.02) or has_robotic_mouse:
            suspicious_obs.append("Unnatural robotic pointer traversal: near-perfect linear movement with negligible speed variance.")

        if cross_disc >= 0.60:
            suspicious_obs.append(f"Cross-layer telemetry decoupling: high divergence between browser interactions and backend requests (discordance: {cross_disc:.3f}).")

        if api_analysis.suspicious_patterns:
            suspicious_obs.extend(api_analysis.suspicious_patterns)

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
        Generates a complete, separate per-session report containing all 9 required sections.
        """
        now_str = datetime.now(timezone.utc).isoformat()
        eval_data = self.evaluate_multi_signal_classification(session_id)
        api_calls_res = self.analyze_session_api_calls(session_id)
        features_res = self.get_session_features(session_id)

        return SessionReportResponse(
            session_id=session_id,
            generated_at=now_str,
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

    def format_session_report_markdown(self, report: SessionReportResponse) -> str:
        """
        Formats the session report as a comprehensive Markdown audit report.
        """
        lines = [
            f"# CrossTrace Behavioral Integrity & Classification Audit Report",
            f"",
            f"- **Session ID:** `{report.session_id}`",
            f"- **Generated At:** {report.generated_at}",
            f"- **Classification:** **{report.classification}**",
            f"- **Behavioral Integrity Score:** `{report.behavioral_integrity_score:.3f}` [0.0 - 1.0]",
            f"- **Policy Decision:** `{report.decision}`",
            f"- **Decision Reason:** {report.decision_reason}",
            f"",
            f"---",
            f"",
            f"## 1. Multi-Signal Classification & Model Output",
            f"",
            f"| Metric | Value |",
            f"| :--- | :--- |",
            f"| **Active Model** | `{report.model_output.get('active_model')}` |",
            f"| **Model Status** | `{report.model_output.get('status')}` |",
            f"| **Model Version** | `{report.model_output.get('model_version') or 'N/A'}` |",
            f"| **Predicted Class** | `{report.model_output.get('predicted_class') or 'N/A'}` |",
            f"| **Human Probability** | `{report.model_output.get('probability_human') if report.model_output.get('probability_human') is not None else 'N/A'}` |",
            f"| **Automated Probability** | `{report.model_output.get('probability_automated') if report.model_output.get('probability_automated') is not None else 'N/A'}` |",
            f"| **Decision Threshold** | `{report.model_output.get('decision_threshold') or '0.50'}` |",
            f"",
            f"### Multi-Signal Risk Decomposition",
            f"",
            f"| Signal Component | Anomaly Score [0.0 - 1.0] | Description |",
            f"| :--- | :--- | :--- |",
            f"| **Browser Motor Dynamics** | `{report.multi_signal_scores.get('browser_score', 0):.3f}` | Pointer velocity dispersion, acceleration, path curvature |",
            f"| **API Anomaly Score** | `{report.multi_signal_scores.get('api_anomaly_score', 0):.3f}` | Repetitive endpoint consumption, client errors |",
            f"| **Sequence Transition** | `{report.multi_signal_scores.get('sequence_score', 0):.3f}` | Page dwell times, navigation without click actions |",
            f"| **API Structural Complexity** | `{report.multi_signal_scores.get('api_structure_score', 0):.3f}` | Payload and query parameter complexity |",
            f"| **Interaction Frequency** | `{report.multi_signal_scores.get('frequency_score', 0):.3f}` | Events/sec and API request burstiness |",
            f"| **Cross-Layer Discordance** | `{report.multi_signal_scores.get('cross_layer_discordance', 0):.3f}` | Divergence between UI motor activity and backend requests |",
            f"",
            f"---",
            f"",
            f"## 2. Main Classification Reasons & Observations",
            f"",
            f"### Primary Reasons",
        ]

        for r in report.main_reasons:
            lines.append(f"- {r}")

        lines.extend([
            f"",
            f"### Human-Like Behavioral Observations",
        ])
        if report.human_like_observations:
            for obs in report.human_like_observations:
                lines.append(f"- [x] {obs}")
        else:
            lines.append("- *No verified human-like motor patterns observed in captured telemetry.*")

        lines.extend([
            f"",
            f"### Suspicious Behavioral Observations",
        ])
        if report.suspicious_observations:
            for obs in report.suspicious_observations:
                lines.append(f"- [!] {obs}")
        else:
            lines.append("- *No automated anomaly or suspicious patterns identified.*")

        lines.extend([
            f"",
            f"### Telemetry Limitations & Signals Not Captured",
        ])
        if report.unavailable_signals_and_limitations:
            for lim in report.unavailable_signals_and_limitations:
                lines.append(f"- * {lim}")
        else:
            lines.append("- *Full multi-channel telemetry captured without channel dropouts.*")

        # API Call records
        lines.extend([
            f"",
            f"---",
            f"",
            f"## 3. Session API Telemetry Records & Burst Analysis",
            f"",
            f"> **Zero-Payload Privacy Policy:** Parameter values, JSON request payloads, authorization tokens, cookies, and passwords are never captured or stored.",
            f"",
            f"- **Total API Calls Logged:** {report.api_calls.total_calls}",
            f"- **Call Rate:** {report.api_calls.analysis.call_rate_per_sec:.2f} calls/sec",
            f"- **Burst Count (<250ms):** {report.api_calls.analysis.burst_count_250ms}",
            f"- **Rapid Burst Count (<100ms):** {report.api_calls.analysis.rapid_burst_count_100ms}",
            f"- **Min Inter-Call Interval:** {report.api_calls.analysis.min_interval_ms or 'N/A'} ms",
            f"- **Mean Inter-Call Interval:** {report.api_calls.analysis.mean_interval_ms or 'N/A'} ms",
            f"- **Unique Endpoints Visited:** {report.api_calls.analysis.unique_endpoints_count}",
            f"",
            f"| Seq | Method | Endpoint | Status | Response Time | Timestamp (UTC) |",
            f"| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])

        if report.api_calls.records:
            for rec in report.api_calls.records[:50]:  # Cap at 50 in table for readability
                lines.append(
                    f"| {rec.sequence_number} | `{rec.http_method}` | `{rec.endpoint}` | `{rec.status_code}` | {rec.response_time_ms:.1f} ms | {rec.timestamp} |"
                )
            if len(report.api_calls.records) > 50:
                lines.append(f"| ... | ... | *({len(report.api_calls.records) - 50} additional records omitted for brevity)* | ... | ... | ... |")
        else:
            lines.append("| - | - | *No API calls recorded for this session* | - | - | - |")

        # 4. Behavioral Feature Vector
        lines.extend([
            f"",
            f"---",
            f"",
            f"## 4. Complete Behavioral Feature Vector (76 Features)",
            f"",
            f"| Feature Name | Category | Value | Unit | Model Used | Status |",
            f"| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])

        for feat in report.features:
            val_str = f"{feat.value:.4f}" if feat.value is not None else "Unavailable"
            unit_str = feat.unit or "-"
            used_str = "YES" if feat.is_model_used else "Diagnostic"
            status_str = "Available" if feat.is_available else "Unavailable"
            lines.append(
                f"| `{feat.key}` | {feat.category} | **{val_str}** | {unit_str} | {used_str} | {status_str} |"
            )

        lines.extend([
            f"",
            f"---",
            f"",
            f"*Confidential Security Report — Generated by CrossTrace Behavioral Integrity Verification System.*",
        ])

        return "\n".join(lines)


# Singleton instance
behavior_evidence_service = BehaviorEvidenceService()
