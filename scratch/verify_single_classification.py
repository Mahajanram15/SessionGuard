import asyncio
import math
import os
from datetime import datetime, timezone
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.session_service import session_service
from backend.app.schemas.session import SessionStartRequest
from backend.app.schemas.api_log import ApiRequestCreate
from backend.app.schemas.behavior import BehaviorBatchRequest, BehaviorEventItem

async def create_human_session(mouse_count: int = 85):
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
    # Natural curved browsing with >= mouse_count points, natural velocity dispersion and pauses
    prev_x, prev_y = 200.0, 220.0
    t_offset = 100
    for i in range(mouse_count):
        dt = 25 + (i % 7) * 6 + (160 if i % 19 == 0 else 0)
        t_offset += dt
        nx = 200.0 + i * 7.5 + math.sin(i * 0.35) * 35.0
        ny = 220.0 + math.cos(i * 0.25) * 45.0 + (i % 5) * 4.0
        dist = math.hypot(nx - prev_x, ny - prev_y)
        vel = (dist / dt) * 1000.0 if dt > 0 else 300.0
        events.append(BehaviorEventItem(
            event_type="mouse_move",
            client_timestamp=now_ms + t_offset,
            event_data={
                "x": round(nx, 1),
                "y": round(ny, 1),
                "distance_px": round(dist, 2),
                "time_delta_ms": dt,
                "velocity_px_s": round(vel, 1),
                "acceleration_px_s2": round((i % 5 - 2) * 12.0, 1),
                "angle_degrees": round((math.degrees(math.atan2(ny - prev_y, nx - prev_x)) + 360) % 360, 1),
                "direction_change_deg": round(abs(math.sin(i * 0.5)) * 28.0, 1),
            }
        ))
        prev_x, prev_y = nx, ny

    events.append(BehaviorEventItem(
        event_type="mouse_click",
        client_timestamp=now_ms + t_offset + 350,
        event_data={"x": round(prev_x), "y": round(prev_y), "button": 0, "click_type": "single", "target_category": "button"}
    ))
    events.append(BehaviorEventItem(
        event_type="mouse_click",
        client_timestamp=now_ms + t_offset + 1450,
        event_data={"x": 480, "y": 360, "button": 0, "click_type": "single", "target_category": "card"}
    ))
    for s_idx in range(6):
        events.append(BehaviorEventItem(
            event_type="scroll",
            client_timestamp=now_ms + t_offset + 2000 + s_idx * 250,
            event_data={"scroll_x": 0, "scroll_y": 100 + s_idx * 90, "delta_x": 0, "delta_y": 90, "velocity_px_s": 420.0 + s_idx * 45.0, "direction": "down", "time_since_last_scroll_ms": 250}
        ))
    await session_service.record_events(BehaviorBatchRequest(session_id=sid, events=events))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses", http_method="GET", status_code=200, response_time_ms=42.0, client_timestamp=now_ms + 1500))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses/details", http_method="GET", status_code=200, response_time_ms=55.0, client_timestamp=now_ms + t_offset + 1600))
    await session_service.end_session(sid, "MANUAL_SESSION_COMPLETED")
    return sid

async def create_synthetic_bot():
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
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses", http_method="GET", status_code=200, response_time_ms=45.0, client_timestamp=now_ms + 1820))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses/details", http_method="GET", status_code=200, response_time_ms=50.0, client_timestamp=now_ms + 1950))
    await session_service.end_session(sid, "AUTOMATED_DETERMINISTIC_SIMULATION_COMPLETED")
    return sid

async def create_sparse_session():
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    req = SessionStartRequest(
        user_agent="Mozilla/5.0 Chrome/120.0",
        client_timestamp=now_ms,
        collection_mode="HUMAN",
        task_id="TASK_LEARN_MANUAL",
    )
    s = await session_service.create_session(req, "127.0.0.1")
    sid = s.session_id
    await session_service.record_events(BehaviorBatchRequest(session_id=sid, events=[
        BehaviorEventItem(event_type="mouse_click", client_timestamp=now_ms + 50, event_data={"x": 300, "y": 150}),
        BehaviorEventItem(event_type="visibility", client_timestamp=now_ms + 100, event_data={"state": "visible"}),
    ]))
    await session_service.end_session(sid, "MANUAL_SESSION_COMPLETED")
    return sid

def inspect_everywhere(client: TestClient, dash_by_id: dict, sid: str, label: str):
    risk = client.get(f"/api/risk/{sid}").json()
    expl = client.get(f"/api/explanation/{sid}").json()
    rep_json = client.get(f"/api/session/{sid}/report?format=json").json()
    rep_md = client.get(f"/api/session/{sid}/report?format=markdown").text
    dash_item = dash_by_id.get(sid, {})

    ml_cls = (risk.get("ml_inference") or {}).get("predicted_class")
    ml_p_auto = (risk.get("ml_inference") or {}).get("probability_automated")

    md_class_line = [ln for ln in rep_md.splitlines() if ln.startswith("- **Classification:**")]
    md_has_policy_dec = any("Policy Decision" in ln for ln in rep_md.splitlines())

    print(f"\n=== {label} ({sid}) ===")
    print(f"ML Model:                 class={ml_cls}, p_auto={ml_p_auto}")
    print(f"Session List (/dashboard): classification={dash_item.get('classification')}, risk_score={dash_item.get('risk_score')}, decision={dash_item.get('decision')}")
    print(f"Risk API (/risk):          score={risk.get('behavioral_integrity_score')}, decision={risk.get('decision', {}).get('action')}")
    print(f"Explanation (/explanation): classification={expl.get('classification')}, score={expl.get('behavioral_integrity_score')}")
    print(f"Exported Report JSON:      classification={rep_json.get('classification')}, score={rep_json.get('behavioral_integrity_score')}")
    print(f"Exported Report Markdown:  {md_class_line[0] if md_class_line else 'MISSING'} | has Policy Decision line: {md_has_policy_dec}")

def main():
    cache_path = session_service._get_cache_path()
    backup = None
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            backup = f.read()

    created = []
    try:
        sid_human_full = asyncio.run(create_human_session(mouse_count=85))
        sid_human_short = asyncio.run(create_human_session(mouse_count=35))
        sid_bot = asyncio.run(create_synthetic_bot())
        sid_sparse = asyncio.run(create_sparse_session())
        created.extend([sid_human_full, sid_human_short, sid_bot, sid_sparse])

        client = TestClient(app)
        dash = client.get("/api/dashboard/stats").json()
        dash_by_id = {x["session_id"]: x for x in dash.get("recent_flagged_sessions", [])}

        inspect_everywhere(client, dash_by_id, sid_human_full, "HUMAN SESSION (85 mouse events)")
        inspect_everywhere(client, dash_by_id, sid_human_short, "SHORT HUMAN SESSION (35 mouse events)")
        inspect_everywhere(client, dash_by_id, sid_bot, "SYNTHETIC BOT SESSION (25 events)")
        inspect_everywhere(client, dash_by_id, sid_sparse, "SPARSE IDLE SESSION (2 events)")
        inspect_everywhere(client, dash_by_id, "sess_c77d070c5dfc49e9b956", "LIVE HUMAN SESSION (sess_c77d070c5dfc49e9b956)")
        inspect_everywhere(client, dash_by_id, "sess_962ed4f74a144c3ba849", "LIVE BOT SESSION (sess_962ed4f74a144c3ba849)")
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
