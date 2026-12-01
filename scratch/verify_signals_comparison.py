import asyncio
import os
from datetime import datetime, timezone
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.session_service import session_service
from backend.app.schemas.session import SessionStartRequest
from backend.app.schemas.api_log import ApiRequestCreate
from backend.app.schemas.behavior import BehaviorBatchRequest, BehaviorEventItem

async def create_and_eval_manual():
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    req = SessionStartRequest(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0",
        client_timestamp=now_ms,
        collection_mode="HUMAN",
        task_id="TASK_LEARN_MANUAL",
    )
    s = await session_service.create_session(req, "127.0.0.1")
    sid = s.session_id

    events = []
    for i in range(35):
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
    await session_service.record_events(BehaviorBatchRequest(session_id=sid, events=events))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses", http_method="GET", status_code=200, response_time_ms=42.0, client_timestamp=now_ms+1900))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses/details", http_method="GET", status_code=200, response_time_ms=58.0, client_timestamp=now_ms+3950))
    await session_service.end_session(sid, "MANUAL_SESSION_COMPLETED")
    return sid

async def create_and_eval_bot():
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    req = SessionStartRequest(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0",
        client_timestamp=now_ms,
        collection_mode="AUTOMATED",
        automation_condition="AUTOMATED_DETERMINISTIC",
        task_id="TASK_LEARN_AUTOMATION",
        label=1,
    )
    s = await session_service.create_session(req, "127.0.0.1")
    sid = s.session_id

    events = []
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
    events.append(BehaviorEventItem(
        event_type="mouse_click",
        client_timestamp=now_ms + 580,
        event_data={"x": 450, "y": 320, "button": 0, "click_type": "single", "time_since_last_click_ms": 550, "target_category": "button"}
    ))
    for k in range(6):
        events.append(BehaviorEventItem(
            event_type="key_meta",
            client_timestamp=now_ms + 750 + k * 120,
            event_data={"dwell_ms": 70, "flight_ms": 50, "inter_key_interval_ms": 120, "is_backspace": False, "is_paste": False}
        ))
    events.append(BehaviorEventItem(
        event_type="scroll",
        client_timestamp=now_ms + 1550,
        event_data={"scroll_x": 0, "scroll_y": 220, "delta_x": 0, "delta_y": 220, "velocity_px_s": 1500.0, "direction": "down", "time_since_last_scroll_ms": 100}
    ))
    events.append(BehaviorEventItem(
        event_type="navigation",
        client_timestamp=now_ms + 1800,
        event_data={"path": "/api/courses/details?course_id=course_cs101", "referrer": "/api/courses", "dwell_time_ms": 1800, "sequence_number": 2}
    ))
    await session_service.record_events(BehaviorBatchRequest(session_id=sid, events=events))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses", http_method="GET", status_code=200, response_time_ms=45.0, client_timestamp=now_ms+1820))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses/details", http_method="GET", status_code=200, response_time_ms=50.0, client_timestamp=now_ms+1860))
    await session_service.end_session(sid, "AUTOMATED_DETERMINISTIC_SIMULATION_COMPLETED")
    return sid

def summarize_via_api(client: TestClient, sid: str, label: str):
    events = session_service.get_session_events(sid) or []
    counts = {}
    for ev in events:
        et = ev.get("event_type", "unknown")
        counts[et] = counts.get(et, 0) + 1
    api_calls = session_service.get_session_api_requests(sid) or []

    risk = client.get(f"/api/risk/{sid}").json()
    expl = client.get(f"/api/explanation/{sid}").json()

    print(f"\n=== {label} ({sid}) ===")
    print(f"Recorded Event Breakdown: {counts} (total={len(events)})")
    print(f"Recorded API Calls: {len(api_calls)} -> {[c['endpoint'] for c in api_calls]}")
    print(f"ML Inference: class={risk.get('ml_inference', {}).get('predicted_class')}, p_auto={risk.get('ml_inference', {}).get('probability_automated')}")
    print(f"Multi-Signal: classification={expl.get('classification')}, score={risk.get('behavioral_integrity_score')}, decision={risk.get('decision', {}).get('action')}")
    print(f"HUMAN-LIKE SIGNALS ({len(expl.get('human_like_observations', []))}):")
    for s in expl.get("human_like_observations", []):
        print(f"  - {s}")
    print(f"ANOMALY SIGNALS ({len(expl.get('suspicious_observations', []))}):")
    for s in expl.get("suspicious_observations", []):
        print(f"  - {s}")

def main():
    cache_path = session_service._get_cache_path()
    backup = None
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            backup = f.read()

    created = []
    try:
        client = TestClient(app)
        sid_manual = asyncio.run(create_and_eval_manual())
        sid_bot = asyncio.run(create_and_eval_bot())
        created.extend([sid_manual, sid_bot])

        summarize_via_api(client, sid_manual, "TEST 1: MANUAL SESSION")
        summarize_via_api(client, sid_bot, "TEST 2: SYNTHETIC BOT SESSION")
        summarize_via_api(client, "sess_54dc2e944c034ca78098", "EXISTING HUMAN SESSION")
        summarize_via_api(client, "sess_c63f733f96414aa2850c", "EXISTING BOT SESSION")
    finally:
        for sid in created:
            for d in (
                session_service._sessions,
                session_service._events_by_session,
                session_service._events_count,
                session_service._api_requests,
                session_service._api_requests_count,
                session_service._features_by_session,
                session_service._predictions_by_session,
            ):
                d.pop(sid, None)
        if backup is not None:
            with open(cache_path, "w", encoding="utf-8") as f:
                f.write(backup)
        session_service._load_cache()

if __name__ == "__main__":
    main()
