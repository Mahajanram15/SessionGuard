import os
import time
import fitz
from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.session_service import session_service

def log_api_via_http(client: TestClient, sid: str, method: str, endpoint: str, status_code: int, rt_ms: float, param_keys: list, ts_ms: int):
    r = client.post("/api/api-requests", json={
        "session_id": sid,
        "endpoint": endpoint,
        "http_method": method,
        "status_code": status_code,
        "response_time_ms": rt_ms,
        "request_size_bytes": 0,
        "response_size_bytes": 512,
        "headers_fingerprint": "browser_fetch_v1",
        "client_timestamp": ts_ms,
        "param_keys": param_keys,
        "payload_keys": [],
    })
    assert r.status_code == 201, f"Failed to log api request: {r.text}"
    return r.json()

def main():
    cache_path = session_service._get_cache_path()
    backup = None
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            backup = f.read()

    created = []
    try:
        client = TestClient(app)
        base_ms = int(time.time() * 1000)

        # ------------------------------------------------------------------
        # 1. Human Session: spaced realistic interactions (2 actual API calls)
        # ------------------------------------------------------------------
        h_start = client.post("/api/session/start", json={
            "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0",
            "client_timestamp": base_ms,
            "collection_mode": "HUMAN",
            "task_id": "TASK_LEARN_MANUAL",
        }).json()
        sid_human = h_start["session_id"]
        created.append(sid_human)

        # Record human UI events
        h_events = [
            {"event_type": "mouse_move", "client_timestamp": base_ms + 100 + i * 40, "event_data": {"x": 200 + i * 12, "y": 240 + (i % 5) * 9, "distance_px": 15.0, "time_delta_ms": 40, "velocity_px_s": 350.0 + (i % 4) * 50.0}}
            for i in range(25)
        ]
        h_events.append({"event_type": "mouse_click", "client_timestamp": base_ms + 1200, "event_data": {"x": 450, "y": 320, "button": 0}})
        client.post("/api/behavior/events", json={"session_id": sid_human, "events": h_events})

        # Actual spaced human API calls (2 calls, 1800ms apart)
        r1 = client.get("/api/courses/search?q=systems&limit=10")
        log_api_via_http(client, sid_human, "GET", "/api/courses/search", r1.status_code, 18.4, ["limit", "q"], base_ms + 1250)
        r2 = client.get("/api/courses/details?id=course_cs101")
        log_api_via_http(client, sid_human, "GET", "/api/courses/details", r2.status_code, 14.2, ["id"], base_ms + 3050)

        client.post("/api/session/end", json={"session_id": sid_human, "end_reason": "MANUAL_SESSION_COMPLETED"})

        # ------------------------------------------------------------------
        # 2. Automated Bot Session: exact 12 API calls across 4 rapid waves
        # ------------------------------------------------------------------
        bot_base_ms = base_ms + 10000
        b_start = client.post("/api/session/start", json={
            "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0",
            "client_timestamp": bot_base_ms,
            "collection_mode": "AUTOMATED",
            "automation_condition": "AUTOMATED_DETERMINISTIC",
            "task_id": "TASK_LEARN_AUTOMATION",
            "label": 1,
        }).json()
        sid_bot = b_start["session_id"]
        created.append(sid_bot)

        b_events = [
            {"event_type": "mouse_move", "client_timestamp": bot_base_ms + i * 33, "event_data": {"x": 120 + i * 25, "y": 180 + i * 20, "distance_px": 32.0, "time_delta_ms": 33, "velocity_px_s": 960.0}}
            for i in range(16)
        ]
        b_events.append({"event_type": "mouse_click", "client_timestamp": bot_base_ms + 580, "event_data": {"x": 450, "y": 320, "button": 0}})
        b_events.append({"event_type": "scroll", "client_timestamp": bot_base_ms + 1550, "event_data": {"delta_y": 220, "velocity_px_s": 1500.0, "direction": "down"}})
        b_events.append({"event_type": "navigation", "client_timestamp": bot_base_ms + 1800, "event_data": {"path": "/api/courses/details?course_id=course_cs101", "dwell_time_ms": 1800, "sequence_number": 2}})
        client.post("/api/behavior/events", json={"session_id": sid_bot, "events": b_events})

        waves = [
            [
                ("/courses?page=1&page_size=10", "/api/courses", ["page", "page_size"]),
                ("/courses?category=Computer+Science&page=1&page_size=10", "/api/courses", ["category", "page", "page_size"]),
                ("/courses?category=Cybersecurity&difficulty=Beginner", "/api/courses", ["category", "difficulty"]),
            ],
            [
                ("/courses/search?q=python&limit=10", "/api/courses/search", ["limit", "q"]),
                ("/courses/search?q=security&limit=10", "/api/courses/search", ["limit", "q"]),
                ("/courses/search?q=machine&limit=10", "/api/courses/search", ["limit", "q"]),
            ],
            [
                ("/courses/details?id=course_cs101", "/api/courses/details", ["id"]),
                ("/courses/details?id=course_ml201", "/api/courses/details", ["id"]),
                ("/courses/details?id=course_sec301", "/api/courses/details", ["id"]),
            ],
            [
                ("/courses/details?id=course_web102", "/api/courses/details", ["id"]),
                ("/courses/details?id=course_dsa202", "/api/courses/details", ["id"]),
                ("/courses/details?id=course_cloud302", "/api/courses/details", ["id"]),
            ],
        ]

        ts_cursor = bot_base_ms + 1820
        for w_idx, wave in enumerate(waves):
            for idx, (url, ep, pkeys) in enumerate(wave):
                resp = client.get(f"/api{url}")
                assert resp.status_code == 200
                # Simulate realistic ~2ms intra-wave spacing and ~35ms inter-wave pause
                req_ts = ts_cursor + idx * 2
                log_api_via_http(client, sid_bot, "GET", ep, resp.status_code, 8.5 + idx, pkeys, req_ts)
            ts_cursor += 35

        client.post("/api/session/end", json={"session_id": sid_bot, "end_reason": "AUTOMATED_DETERMINISTIC_SIMULATION_COMPLETED"})

        # ------------------------------------------------------------------
        # 3. Validate Classification Integrity (Human with 12 spaced calls)
        # ------------------------------------------------------------------
        h12_base = base_ms + 20000
        h12_start = client.post("/api/session/start", json={
            "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0",
            "client_timestamp": h12_base,
            "collection_mode": "HUMAN",
            "task_id": "TASK_LEARN_MANUAL",
        }).json()
        sid_h12 = h12_start["session_id"]
        created.append(sid_h12)
        client.post("/api/behavior/events", json={"session_id": sid_h12, "events": [
            {"event_type": "mouse_move", "client_timestamp": h12_base + 100 + i * 40, "event_data": {"x": 100 + i * 10, "y": 150 + (i % 5) * 10, "distance_px": 14.0, "time_delta_ms": 40, "velocity_px_s": 320.0 + (i % 6) * 60.0}}
            for i in range(25)
        ]})
        for j in range(12):
            ep = "/api/courses" if j % 2 == 0 else "/api/courses/details"
            log_api_via_http(client, sid_h12, "GET", ep, 200, 22.0, ["id"] if j % 2 else ["page"], h12_base + 1000 + j * 1500)
        client.post("/api/session/end", json={"session_id": sid_h12, "end_reason": "MANUAL_SESSION_COMPLETED"})

        # ------------------------------------------------------------------
        # Inspect and assert all outputs across API Calls, Risk, Dashboard, PDF
        # ------------------------------------------------------------------
        h_api = client.get(f"/api/session/{sid_human}/api-calls").json()
        b_api = client.get(f"/api/session/{sid_bot}/api-calls").json()
        h12_expl = client.get(f"/api/explanation/{sid_h12}").json()
        h12_risk = client.get(f"/api/risk/{sid_h12}").json()
        h_risk = client.get(f"/api/risk/{sid_human}").json()
        b_risk = client.get(f"/api/risk/{sid_bot}").json()
        h_rep = client.get(f"/api/session/{sid_human}/report?format=json").json()
        b_rep = client.get(f"/api/session/{sid_bot}/report?format=json").json()
        b_pdf_res = client.get(f"/api/session/{sid_bot}/report")
        h_pdf_res = client.get(f"/api/session/{sid_human}/report")

        b_pdf_text = "\n".join(p.get_text() for p in fitz.open(stream=b_pdf_res.content, filetype="pdf"))
        h_pdf_text = "\n".join(p.get_text() for p in fitz.open(stream=h_pdf_res.content, filetype="pdf"))

        assert h_api["total_calls"] == 2
        assert b_api["total_calls"] == 12
        assert h_rep["api_calls"]["total_calls"] == 2
        assert b_rep["api_calls"]["total_calls"] == 12
        assert "Total Calls: 12" in b_pdf_text
        assert "Total Calls: 2" in h_pdf_text

        # Session isolation check
        assert all(r["session_id"] == sid_human for r in h_api["records"])
        assert all(r["session_id"] == sid_bot for r in b_api["records"])

        # Ordering check
        b_ts = [r["client_timestamp"] for r in b_api["records"]]
        assert b_ts == sorted(b_ts), f"Bot timestamps not sorted: {b_ts}"

        # Classification integrity check: 12 spaced human calls remain HUMAN & low risk
        assert h12_expl["classification"] == "HUMAN"
        assert h12_risk["decision"]["action"] == "ALLOW"

        print("=== HUMAN SESSION ===")
        print(f"Session ID:        {sid_human}")
        print(f"API Calls:         {h_api['total_calls']}")
        print(f"Call Rate:         {h_api['analysis']['call_rate_per_sec']} req/s")
        print(f"Burst <250ms:      {h_api['analysis']['burst_count_250ms']}")
        print(f"Rapid <100ms:      {h_api['analysis']['rapid_burst_count_100ms']}")
        print(f"Min / Mean Int:    {h_api['analysis']['min_interval_ms']} / {h_api['analysis']['mean_interval_ms']} ms")
        print(f"Unique Endpoints:  {h_api['analysis']['unique_endpoints_count']}")
        print(f"Risk / Decision:   {h_risk['behavioral_integrity_score']} / {h_risk['decision']['action']}")
        print(f"PDF Report Calls:  {h_rep['api_calls']['total_calls']} (Total Calls: 2 verified in PDF)")

        print("\n=== AUTOMATED BOT SESSION ===")
        print(f"Session ID:        {sid_bot}")
        print(f"API Calls:         {b_api['total_calls']}")
        print(f"Call Rate:         {b_api['analysis']['call_rate_per_sec']} req/s")
        print(f"Burst <250ms:      {b_api['analysis']['burst_count_250ms']}")
        print(f"Rapid <100ms:      {b_api['analysis']['rapid_burst_count_100ms']}")
        print(f"Min / Mean Int:    {b_api['analysis']['min_interval_ms']} / {b_api['analysis']['mean_interval_ms']} ms")
        print(f"Unique Endpoints:  {b_api['analysis']['unique_endpoints_count']}")
        print(f"Risk / Decision:   {b_risk['behavioral_integrity_score']} / {b_risk['decision']['action']}")
        print(f"PDF Report Calls:  {b_rep['api_calls']['total_calls']} (Total Calls: 12 verified in PDF)")

        print("\n=== CLASSIFICATION INTEGRITY (HUMAN + 12 SPACED API CALLS) ===")
        print(f"Session ID:        {sid_h12}")
        print(f"Classification:    {h12_expl['classification']} | Risk: {h12_risk['behavioral_integrity_score']} | Decision: {h12_risk['decision']['action']}")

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
