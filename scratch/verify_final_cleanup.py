import asyncio
import os
import fitz
from datetime import datetime, timezone
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.session_service import session_service
from backend.app.schemas.session import SessionStartRequest
from backend.app.schemas.api_log import ApiRequestCreate
from backend.app.schemas.behavior import BehaviorBatchRequest, BehaviorEventItem

async def create_manual_session():
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    req = SessionStartRequest(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0",
        client_timestamp=now_ms,
        collection_mode="HUMAN",
        task_id="TASK_LEARN_MANUAL",
    )
    s = await session_service.create_session(req, "127.0.0.1")
    sid = s.session_id
    events = [
        BehaviorEventItem(event_type="mouse_move", client_timestamp=now_ms + 100 + i * 35, event_data={
            "x": 150 + i * 11 + (i % 3) * 5,
            "y": 210 + i * 7 - (i % 4) * 3,
            "distance_px": 14.0 + (i % 5) * 3.0,
            "time_delta_ms": 35,
            "velocity_px_s": 350.0 + (i % 6) * 45.0,
        })
        for i in range(25)
    ]
    events.append(BehaviorEventItem(event_type="mouse_click", client_timestamp=now_ms + 1200, event_data={"x": 420, "y": 360, "button": 0}))
    events.append(BehaviorEventItem(event_type="scroll", client_timestamp=now_ms + 1500, event_data={"delta_y": 150, "velocity_px_s": 400.0, "direction": "down"}))
    await session_service.record_events(BehaviorBatchRequest(session_id=sid, events=events))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses", http_method="GET", status_code=200, response_time_ms=42.0, client_timestamp=now_ms + 1300))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses/details", http_method="GET", status_code=200, response_time_ms=55.0, client_timestamp=now_ms + 2600))
    await session_service.end_session(sid, "MANUAL_SESSION_COMPLETED")
    return sid

async def create_synthetic_bot_session():
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    req = SessionStartRequest(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0",
        client_timestamp=now_ms,
        collection_mode="AUTOMATED",
        automation_condition="AUTOMATED_DETERMINISTIC",
        task_id="TASK_LEARN_AUTOMATION",
        label=1,
    )
    s = await session_service.create_session(req, "127.0.0.1")
    sid = s.session_id
    events = [
        BehaviorEventItem(event_type="mouse_move", client_timestamp=now_ms + i * 33, event_data={
            "x": 120 + i * 25,
            "y": 180 + i * 20,
            "distance_px": 32.0,
            "time_delta_ms": 33,
            "velocity_px_s": 960.0,
        })
        for i in range(16)
    ]
    events.append(BehaviorEventItem(event_type="mouse_click", client_timestamp=now_ms + 580, event_data={"x": 450, "y": 320, "button": 0}))
    events.append(BehaviorEventItem(event_type="scroll", client_timestamp=now_ms + 1550, event_data={"delta_y": 220, "velocity_px_s": 1500.0, "direction": "down"}))
    await session_service.record_events(BehaviorBatchRequest(session_id=sid, events=events))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses", http_method="GET", status_code=200, response_time_ms=45.0, client_timestamp=now_ms + 1820))
    await session_service.record_api_request(ApiRequestCreate(session_id=sid, endpoint="/api/courses/details", http_method="GET", status_code=200, response_time_ms=50.0, client_timestamp=now_ms + 1860))
    await session_service.end_session(sid, "AUTOMATED_DETERMINISTIC_SIMULATION_COMPLETED")
    return sid

async def create_unknown_scenario_session():
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    req = SessionStartRequest(
        user_agent="Mozilla/5.0 Chrome/120.0",
        client_timestamp=now_ms,
        collection_mode="UNSPECIFIED",
        task_id="TASK_01",
    )
    s = await session_service.create_session(req, "127.0.0.1")
    sid = s.session_id
    await session_service.record_events(BehaviorBatchRequest(session_id=sid, events=[
        BehaviorEventItem(event_type="mouse_click", client_timestamp=now_ms + 50, event_data={"x": 100, "y": 100})
    ]))
    await session_service.end_session(sid, "USER_EXIT")
    return sid

def verify_session(client: TestClient, dash_by_id: dict, sid: str, expected_class: str, expected_scenario: str):
    dash_item = dash_by_id[sid]
    expl = client.get(f"/api/explanation/{sid}").json()
    risk = client.get(f"/api/risk/{sid}").json()
    api_calls = client.get(f"/api/session/{sid}/api-calls").json()
    rep_json = client.get(f"/api/session/{sid}/report?format=json").json()
    pdf_res = client.get(f"/api/session/{sid}/report")

    assert dash_item["classification"] == expected_class, f"dash mismatch: {dash_item['classification']}"
    assert dash_item["execution_scenario"] == expected_scenario
    assert expl["classification"] == expected_class, f"expl mismatch: {expl['classification']}"
    assert expl["execution_scenario"] == expected_scenario
    assert rep_json["classification"] == expected_class
    assert rep_json["execution_scenario"] == expected_scenario

    # API calls checks
    assert api_calls["analysis"]["human_like_patterns"] == [], f"Unexpected human_like_patterns: {api_calls['analysis']['human_like_patterns']}"
    assert api_calls["analysis"]["suspicious_patterns"] == [], f"Unexpected suspicious_patterns: {api_calls['analysis']['suspicious_patterns']}"

    # PDF checks
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"].startswith("application/pdf")
    assert f'crosstrace-report-{sid}.pdf' in pdf_res.headers["content-disposition"]
    assert pdf_res.content.startswith(b"%PDF-")

    doc = fitz.open(stream=pdf_res.content, filetype="pdf")
    pdf_text = "\n".join(page.get_text() for page in doc)
    assert sid in pdf_text
    assert expected_scenario in pdf_text
    assert expected_class in pdf_text
    assert "Integrity Score" in pdf_text
    assert "Measures unusual mouse movement and interaction patterns." in pdf_text

    # Markdown removed check
    md_res = client.get(f"/api/session/{sid}/report?format=markdown")
    assert md_res.status_code == 422, f"Markdown still accepted: {md_res.status_code}"

    print(f"[PASS] {expected_scenario} ({sid}):")
    print(f"  Dashboard / Explanation / JSON Report / PDF classification = {expected_class}")
    print(f"  Risk Score = {risk['behavioral_integrity_score']} | Decision = {risk['decision']['action']}")
    print(f"  API Calls = {api_calls['total_calls']} (records kept, behavior pattern claims = 0)")
    print(f"  PDF Bytes = {len(pdf_res.content)}, Pages = {len(doc)}")

def main():
    cache_path = session_service._get_cache_path()
    backup = None
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            backup = f.read()

    created = []
    try:
        sid_human = asyncio.run(create_manual_session())
        sid_bot = asyncio.run(create_synthetic_bot_session())
        sid_unk = asyncio.run(create_unknown_scenario_session())
        created.extend([sid_human, sid_bot, sid_unk])

        client = TestClient(app)
        dash = client.get("/api/dashboard/stats").json()
        dash_by_id = {x["session_id"]: x for x in dash.get("recent_flagged_sessions", [])}

        verify_session(client, dash_by_id, sid_human, "HUMAN", "Manual Session")
        verify_session(client, dash_by_id, sid_bot, "AUTOMATED", "Synthetic Bot")
        verify_session(client, dash_by_id, sid_unk, "UNKNOWN", "Unknown")
        print("\nALL VERIFICATIONS PASSED!")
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
