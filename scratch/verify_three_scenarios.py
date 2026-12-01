import asyncio
from datetime import datetime, timezone
from backend.app.services.session_service import session_service
from backend.app.schemas.session import SessionStartRequest
from backend.app.schemas.api_log import ApiRequestCreate
from backend.app.schemas.behavior import BehaviorBatchRequest, BehaviorEventItem
from backend.app.services.behavior_evidence_service import behavior_evidence_service
from backend.app.services.risk_service import risk_service

async def test_scenario_1_idle():
    print("\n" + "="*70)
    print("SCENARIO 1: Manual Session with No Interaction (Idle)")
    print("="*70)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    req = SessionStartRequest(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        client_timestamp=now_ms,
        collection_mode="HUMAN",
        task_id="TASK_LEARN_MANUAL",
    )
    s = await session_service.create_session(req, "127.0.0.1")
    sid = s.session_id

    # Minimal UI events from clicking "Start Session" button, then completely idle
    events = [
        BehaviorEventItem(event_type="mouse_click", client_timestamp=now_ms+50, event_data={"x": 340, "y": 120, "button": 0}),
        BehaviorEventItem(event_type="mouse_move", client_timestamp=now_ms+80, event_data={"x": 342, "y": 121, "distance_px": 2.2, "time_delta_ms": 30, "velocity_px_s": 73.0}),
        BehaviorEventItem(event_type="visibility", client_timestamp=now_ms+100, event_data={"state": "visible"}),
    ]
    await session_service.record_events(BehaviorBatchRequest(session_id=sid, events=events))
    end_res = await session_service.end_session(sid, "COMPLETED")

    risk_res = await risk_service.get_risk_score(sid)
    expl_res = await risk_service.get_explanation(sid)

    print(f"Session ID:                   {sid}")
    print(f"Total Events Captured:        {end_res.total_events_captured}")
    print(f"Multi-Signal Classification:  {expl_res.classification}")
    print(f"Policy Decision:              {risk_res.decision.action}")
    print(f"Decision Reason:              {risk_res.decision.reason}")
    print(f"Behavioral Integrity Score:   {risk_res.behavioral_integrity_score:.3f}")
    if risk_res.ml_inference:
        print(f"ML Model Active:              {risk_res.ml_inference.active_model}")
        print(f"ML Model Status:              {risk_res.ml_inference.status}")
        print(f"ML Predicted Class:           {risk_res.ml_inference.predicted_class}")
        print(f"ML Probability Automated:     {risk_res.ml_inference.probability_automated}")

    return {
        "scenario": "Manual Session with No Interaction (Idle)",
        "session_id": sid,
        "total_events": end_res.total_events_captured,
        "classification": expl_res.classification,
        "decision": risk_res.decision.action,
        "reason": risk_res.decision.reason,
        "integrity_score": risk_res.behavioral_integrity_score,
        "ml_predicted_class": risk_res.ml_inference.predicted_class if risk_res.ml_inference else None,
        "ml_prob_auto": risk_res.ml_inference.probability_automated if risk_res.ml_inference else None,
    }

async def test_scenario_2_normal_browsing():
    print("\n" + "="*70)
    print("SCENARIO 2: Manual Session with Normal Browsing")
    print("="*70)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    req = SessionStartRequest(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        client_timestamp=now_ms,
        collection_mode="HUMAN",
        task_id="TASK_LEARN_MANUAL",
    )
    s = await session_service.create_session(req, "127.0.0.1")
    sid = s.session_id

    # 45 natural human browsing events: curved mouse movements with variable velocity, clicks, scrolling
    events = []
    # Natural mouse trajectory
    for i in range(35):
        t = i / 35.0
        # Curved path with variable velocity
        events.append(BehaviorEventItem(
            event_type="mouse_move",
            client_timestamp=now_ms + 100 + i * (28 + (i % 5) * 6),
            event_data={
                "x": 150 + i * 14 + (i % 4) * 8,
                "y": 200 + int((i ** 1.3) * 3) % 180,
                "distance_px": 12.0 + (i % 7) * 4,
                "time_delta_ms": 28 + (i % 5) * 6,
                "velocity_px_s": 320.0 + (i % 6) * 75.0,
                "acceleration_px_s2": 15.0 - (i % 5) * 5.0,
                "angle_degrees": 25.0 + (i % 8) * 9.0,
                "direction_change_deg": (i % 5) * 4.5,
            }
        ))
    # Human clicks
    events.append(BehaviorEventItem(
        event_type="mouse_click",
        client_timestamp=now_ms + 1800,
        event_data={"x": 580, "y": 320, "button": 0, "click_type": "single", "target_category": "card"}
    ))
    events.append(BehaviorEventItem(
        event_type="mouse_click",
        client_timestamp=now_ms + 2600,
        event_data={"x": 620, "y": 410, "button": 0, "click_type": "single", "target_category": "button"}
    ))
    # Human scrolls
    for s_idx in range(4):
        events.append(BehaviorEventItem(
            event_type="scroll",
            client_timestamp=now_ms + 3200 + s_idx * 400,
            event_data={
                "scroll_x": 0,
                "scroll_y": 150 + s_idx * 120,
                "delta_x": 0,
                "delta_y": 120,
                "velocity_px_s": 450.0 + (s_idx % 3) * 80.0,
                "direction": "down",
                "time_since_last_scroll_ms": 380,
            }
        ))
    # Navigation
    events.append(BehaviorEventItem(
        event_type="navigation",
        client_timestamp=now_ms + 4900,
        event_data={"path": "/courses/cs101", "referrer": "/courses", "dwell_time_ms": 4800, "sequence_number": 2}
    ))

    await session_service.record_events(BehaviorBatchRequest(session_id=sid, events=events))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses", http_method="GET", status_code=200, response_time_ms=42.0, client_timestamp=now_ms+1900))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses/details", http_method="GET", status_code=200, response_time_ms=58.0, client_timestamp=now_ms+4950))

    end_res = await session_service.end_session(sid, "COMPLETED")
    risk_res = await risk_service.get_risk_score(sid)
    expl_res = await risk_service.get_explanation(sid)

    print(f"Session ID:                   {sid}")
    print(f"Total Events Captured:        {end_res.total_events_captured}")
    print(f"Multi-Signal Classification:  {expl_res.classification}")
    print(f"Policy Decision:              {risk_res.decision.action}")
    print(f"Decision Reason:              {risk_res.decision.reason}")
    print(f"Behavioral Integrity Score:   {risk_res.behavioral_integrity_score:.3f}")
    if risk_res.ml_inference:
        print(f"ML Model Active:              {risk_res.ml_inference.active_model}")
        print(f"ML Model Status:              {risk_res.ml_inference.status}")
        print(f"ML Predicted Class:           {risk_res.ml_inference.predicted_class}")
        print(f"ML Probability Automated:     {risk_res.ml_inference.probability_automated}")

    return {
        "scenario": "Manual Session with Normal Browsing",
        "session_id": sid,
        "total_events": end_res.total_events_captured,
        "classification": expl_res.classification,
        "decision": risk_res.decision.action,
        "reason": risk_res.decision.reason,
        "integrity_score": risk_res.behavioral_integrity_score,
        "ml_predicted_class": risk_res.ml_inference.predicted_class if risk_res.ml_inference else None,
        "ml_prob_auto": risk_res.ml_inference.probability_automated if risk_res.ml_inference else None,
    }

async def test_scenario_3_synthetic_bot():
    print("\n" + "="*70)
    print("SCENARIO 3: Synthetic Bot Session (handleRunSyntheticBotSimulation)")
    print("="*70)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    req = SessionStartRequest(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        client_timestamp=now_ms,
        collection_mode="AUTOMATED",
        automation_condition="AUTOMATED_DETERMINISTIC",
        task_id="TASK_LEARN_AUTOMATION",
        label=1,
    )
    s = await session_service.create_session(req, "127.0.0.1")
    sid = s.session_id

    # Exact synthetic bot events matching handleRunSyntheticBotSimulation
    events = []
    # 16 linear mouse moves (constant velocity, zero curvature, straightness = 1.0, vel_std = 0.0)
    for i in range(16):
        events.append(BehaviorEventItem(
            event_type="mouse_move",
            client_timestamp=now_ms + i * 33,
            event_data={
                "x": 120 + i * 25,
                "y": 180 + i * 20,
                "distance_px": 32.0,
                "time_delta_ms": 33,
                "velocity_px_s": 960.0,
                "acceleration_px_s2": 0.0,
                "angle_degrees": 38.6,
                "direction_change_deg": 0.0,
            }
        ))
    # Robotic click
    events.append(BehaviorEventItem(
        event_type="mouse_click",
        client_timestamp=now_ms + 580,
        event_data={"x": 450, "y": 320, "button": 0, "click_type": "single", "time_since_last_click_ms": 550, "target_category": "button"}
    ))
    # Robotic keystroke intervals (constant 70ms dwell, 50ms flight, 0 variance)
    for k in range(6):
        events.append(BehaviorEventItem(
            event_type="key_meta",
            client_timestamp=now_ms + 750 + k * 120,
            event_data={"dwell_ms": 70, "flight_ms": 50, "inter_key_interval_ms": 120, "is_backspace": False, "is_paste": False}
        ))
    # Robotic scroll burst
    events.append(BehaviorEventItem(
        event_type="scroll",
        client_timestamp=now_ms + 1550,
        event_data={"scroll_x": 0, "scroll_y": 220, "delta_x": 0, "delta_y": 220, "velocity_px_s": 1500.0, "direction": "down", "time_since_last_scroll_ms": 100}
    ))
    # Robotic navigation
    events.append(BehaviorEventItem(
        event_type="navigation",
        client_timestamp=now_ms + 1800,
        event_data={"path": "/api/courses/details?course_id=course_cs101", "referrer": "/api/courses", "dwell_time_ms": 1800, "sequence_number": 2}
    ))

    await session_service.record_events(BehaviorBatchRequest(session_id=sid, events=events))
    # Domain API calls in rapid succession
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses", http_method="GET", status_code=200, response_time_ms=45.0, client_timestamp=now_ms+1820))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses/details", http_method="GET", status_code=200, response_time_ms=50.0, client_timestamp=now_ms+1860))

    end_res = await session_service.end_session(sid, "COMPLETED")
    risk_res = await risk_service.get_risk_score(sid)
    expl_res = await risk_service.get_explanation(sid)

    print(f"Session ID:                   {sid}")
    print(f"Total Events Captured:        {end_res.total_events_captured}")
    print(f"Multi-Signal Classification:  {expl_res.classification}")
    print(f"Policy Decision:              {risk_res.decision.action}")
    print(f"Decision Reason:              {risk_res.decision.reason}")
    print(f"Behavioral Integrity Score:   {risk_res.behavioral_integrity_score:.3f}")
    if risk_res.ml_inference:
        print(f"ML Model Active:              {risk_res.ml_inference.active_model}")
        print(f"ML Model Status:              {risk_res.ml_inference.status}")
        print(f"ML Predicted Class:           {risk_res.ml_inference.predicted_class}")
        print(f"ML Probability Automated:     {risk_res.ml_inference.probability_automated}")

    return {
        "scenario": "Synthetic Bot Session",
        "session_id": sid,
        "total_events": end_res.total_events_captured,
        "classification": expl_res.classification,
        "decision": risk_res.decision.action,
        "reason": risk_res.decision.reason,
        "integrity_score": risk_res.behavioral_integrity_score,
        "ml_predicted_class": risk_res.ml_inference.predicted_class if risk_res.ml_inference else None,
        "ml_prob_auto": risk_res.ml_inference.probability_automated if risk_res.ml_inference else None,
    }

async def main():
    r1 = await test_scenario_1_idle()
    r2 = await test_scenario_2_normal_browsing()
    r3 = await test_scenario_3_synthetic_bot()
    print("\n" + "="*70)
    print("ALL THREE SCENARIOS COMPLETED SUCCESSFULLY")
    print("="*70)

if __name__ == "__main__":
    asyncio.run(main())
