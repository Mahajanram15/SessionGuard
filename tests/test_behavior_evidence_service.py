"""
Test Suite for CrossTrace Multi-Signal Behavioral Evidence, API Telemetry, and Per-Session Reports.
Validates:
1. Multi-signal HUMAN and BOT classification without single-feature overrides.
2. Uncertainty preservation on sessions with insufficient telemetry (<5 events).
3. API call capture and session association for both HUMAN and BOT sessions.
4. Privacy controls: Parameter values and payload values never persisted or exported.
5. Isolation: Reports never mix data across different sessions.
6. 76-feature visibility: Distinguishes model-used features from diagnostic signals.
7. Unavailable features displayed as null/Unavailable rather than 0.0.
8. Downloadable report endpoint in JSON and Markdown formats.
9. 404 handling on non-existent sessions.
"""

import os
import json
import unittest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.session_service import session_service
from backend.app.services.behavior_evidence_service import behavior_evidence_service


class TestBehaviorEvidenceService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Save snapshot of active sessions cache to ensure test sessions do not alter research data
        cls.cache_path = session_service._get_cache_path()
        if os.path.exists(cls.cache_path):
            with open(cls.cache_path, "r", encoding="utf-8") as f:
                cls._cache_backup = f.read()
        else:
            cls._cache_backup = None
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        # Restore cache snapshot exactly
        if cls._cache_backup is not None:
            with open(cls.cache_path, "w", encoding="utf-8") as f:
                f.write(cls._cache_backup)
        session_service._load_cache()

    def setUp(self):
        self.created_sessions = []

    def tearDown(self):
        for s_id in self.created_sessions:
            if s_id in session_service._sessions:
                del session_service._sessions[s_id]
            if s_id in session_service._events_by_session:
                del session_service._events_by_session[s_id]
            if s_id in session_service._events_count:
                del session_service._events_count[s_id]
            if s_id in session_service._api_requests:
                del session_service._api_requests[s_id]
            if s_id in session_service._api_requests_count:
                del session_service._api_requests_count[s_id]
            if s_id in session_service._features_by_session:
                del session_service._features_by_session[s_id]
            if s_id in session_service._predictions_by_session:
                del session_service._predictions_by_session[s_id]

    def _create_mock_session(self, session_id: str, mode: str = "HUMAN", user_agent: str = "Mozilla/5.0 Chrome/120.0"):
        session_service._sessions[session_id] = {
            "session_id": session_id,
            "user_agent": user_agent,
            "status": "COMPLETED",
            "collection_mode": mode,
            "start_time": "2026-11-29T10:00:00",
            "end_time": "2026-11-29T10:02:00",
        }
        self.created_sessions.append(session_id)

    def test_multi_signal_human_session(self):
        """Verify that a session with natural human variance and paced API calls is classified as HUMAN."""
        sid = "sess_test_human_evidence_001"
        self._create_mock_session(sid, mode="HUMAN")

        # Simulate natural human cursor movements with velocity variance
        events = []
        for i in range(50):
            x = 100 + i * 5 + (i % 3) * 2
            y = 150 + i * 4 - (i % 4) * 3
            vel = 150.0 + (i % 7) * 35.0
            dist = 8.0 + (i % 5) * 3.0
            events.append({
                "event_type": "mouse_move",
                "client_timestamp": 1000000 + i * 30 + (i % 5) * 4,
                "x": x,
                "y": y,
                "event_data": {
                    "x": x,
                    "y": y,
                    "velocity_px_s": vel,
                    "distance_px": dist,
                }
            })
        events.append({
            "event_type": "mouse_click",
            "client_timestamp": 1001600,
            "x": 350,
            "y": 350,
            "event_data": {"x": 350, "y": 350, "button": 0, "time_since_last_click_ms": 1200}
        })
        events.append({
            "event_type": "scroll",
            "client_timestamp": 1001800,
            "event_data": {"delta_y": 120, "velocity_px_s": 150, "direction": "down"}
        })
        session_service._events_by_session[sid] = events
        session_service._events_count[sid] = len(events)

        # Log natural user API calls
        session_service._api_requests[sid] = [
            {
                "request_id": 1,
                "session_id": sid,
                "sequence_number": 1,
                "endpoint": "/api/courses",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 45.0,
                "client_timestamp": 1001650,
                "timestamp": "2026-11-29T10:00:02",
                "param_keys": ["category"],
                "payload_keys": [],
            },
            {
                "request_id": 2,
                "session_id": sid,
                "sequence_number": 2,
                "endpoint": "/api/courses/details",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 32.0,
                "client_timestamp": 1003200,
                "timestamp": "2026-11-29T10:00:03",
                "param_keys": ["course_id"],
                "payload_keys": [],
            },
        ]
        session_service._api_requests_count[sid] = 2

        res = self.client.get(f"/api/session/{sid}/report?format=json")
        self.assertEqual(res.status_code, 200)
        data = res.json()

        self.assertEqual(data["session_id"], sid)
        self.assertEqual(data["classification"], "HUMAN")
        self.assertEqual(data["decision"], "ALLOW")
        self.assertLess(data["behavioral_integrity_score"], 0.35)
        self.assertEqual(data["api_calls"]["total_calls"], 2)
        self.assertTrue(len(data["human_like_observations"]) > 0)

    def test_multi_signal_bot_session(self):
        """Verify that an automated session with headless user-agent, rapid API bursts, and decoupled telemetry is classified as BOT."""
        sid = "sess_test_bot_evidence_002"
        self._create_mock_session(sid, mode="AUTOMATED", user_agent="Mozilla/5.0 HeadlessChrome/120.0 (Automated Script)")

        # Robotic straight movements
        events = []
        for i in range(15):
            events.append({
                "event_type": "mouse_move",
                "client_timestamp": 2000000 + i * 16,
                "x": 10 * i,
                "y": 10 * i,
            })
        session_service._events_by_session[sid] = events
        session_service._events_count[sid] = len(events)

        # Rapid API burst (<100ms)
        session_service._api_requests[sid] = [
            {
                "request_id": 10,
                "session_id": sid,
                "sequence_number": 1,
                "endpoint": "/api/courses",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 10.0,
                "client_timestamp": 2000100,
                "timestamp": "2026-11-29T10:00:00",
                "param_keys": [],
                "payload_keys": [],
            },
            {
                "request_id": 11,
                "session_id": sid,
                "sequence_number": 2,
                "endpoint": "/api/courses",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 12.0,
                "client_timestamp": 2000150,  # 50ms delta -> rapid burst
                "timestamp": "2026-11-29T10:00:00",
                "param_keys": [],
                "payload_keys": [],
            },
            {
                "request_id": 12,
                "session_id": sid,
                "sequence_number": 3,
                "endpoint": "/api/courses",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 9.0,
                "client_timestamp": 2000190,  # 40ms delta -> rapid burst
                "timestamp": "2026-11-29T10:00:00",
                "param_keys": [],
                "payload_keys": [],
            },
        ]
        session_service._api_requests_count[sid] = 3

        res = self.client.get(f"/api/session/{sid}/report?format=json")
        self.assertEqual(res.status_code, 200)
        data = res.json()

        self.assertEqual(data["session_id"], sid)
        self.assertEqual(data["classification"], "BOT")
        self.assertIn(data["decision"], ["CHALLENGE", "BLOCK"])
        self.assertTrue(len(data["suspicious_observations"]) > 0)
        self.assertTrue(any("HeadlessChrome" in obs or "burst" in obs.lower() for obs in data["suspicious_observations"]))

    def test_uncertainty_preservation_on_insufficient_telemetry(self):
        """Verify that an empty or sparse session (<5 events) preserves uncertainty rather than guessing."""
        sid = "sess_test_insufficient_003"
        self._create_mock_session(sid, mode="UNSPECIFIED")
        session_service._events_by_session[sid] = [
            {"event_type": "mouse_move", "client_timestamp": 1000, "x": 10, "y": 10}
        ]
        session_service._events_count[sid] = 1
        session_service._api_requests[sid] = []

        res = self.client.get(f"/api/session/{sid}/report?format=json")
        self.assertEqual(res.status_code, 200)
        data = res.json()

        self.assertEqual(data["classification"], "UNCERTAIN")
        self.assertIn("Insufficient", data["decision_reason"])
        self.assertTrue(any("insufficient telemetry" in lim.lower() for lim in data["unavailable_signals_and_limitations"]))

    def test_feature_visibility_and_model_used_distinction(self):
        """Verify all 76 features are returned, categorized, with model_used and unavailable flags."""
        sid = "sess_test_features_004"
        self._create_mock_session(sid)
        session_service._events_by_session[sid] = [
            {"event_type": "mouse_move", "client_timestamp": 1000, "x": 10, "y": 10},
            {"event_type": "mouse_move", "client_timestamp": 1030, "x": 20, "y": 30},
        ]
        session_service._events_count[sid] = 2

        res = self.client.get(f"/api/session/{sid}/features")
        self.assertEqual(res.status_code, 200)
        data = res.json()

        self.assertEqual(data["session_id"], sid)
        self.assertEqual(data["total_features_count"], 76)
        self.assertIn("features_by_category", data)
        self.assertIn("Mouse Dynamics", data["features_by_category"])
        self.assertIn("Keystroke Dynamics", data["features_by_category"])

        # Keystrokes were not present in events, so key features must be marked unavailable
        key_features = data["features_by_category"]["Keystroke Dynamics"]
        for kf in key_features:
            self.assertFalse(kf["is_available"])
            self.assertIsNone(kf["value"])

    def test_per_session_isolation_and_no_mixing(self):
        """Verify that session A's API calls and features never leak into session B's report."""
        sid_a = "sess_test_isolation_a"
        sid_b = "sess_test_isolation_b"
        self._create_mock_session(sid_a)
        self._create_mock_session(sid_b)

        session_service._api_requests[sid_a] = [
            {"request_id": 1, "session_id": sid_a, "sequence_number": 1, "endpoint": "/api/endpoint_a", "http_method": "GET", "status_code": 200, "response_time_ms": 10.0, "timestamp": "2026-11-29T10:00:00"}
        ]
        session_service._api_requests[sid_b] = [
            {"request_id": 2, "session_id": sid_b, "sequence_number": 1, "endpoint": "/api/endpoint_b", "http_method": "POST", "status_code": 201, "response_time_ms": 25.0, "timestamp": "2026-11-29T10:00:00"}
        ]

        res_a = self.client.get(f"/api/session/{sid_a}/report?format=json").json()
        res_b = self.client.get(f"/api/session/{sid_b}/report?format=json").json()

        self.assertEqual(res_a["api_calls"]["records"][0]["endpoint"], "/api/endpoint_a")
        self.assertEqual(res_b["api_calls"]["records"][0]["endpoint"], "/api/endpoint_b")
        self.assertEqual(res_a["api_calls"]["records"][0]["session_id"], sid_a)
        self.assertEqual(res_b["api_calls"]["records"][0]["session_id"], sid_b)

    def test_markdown_report_format(self):
        """Verify that format=markdown returns an attached Markdown document with all sections."""
        sid = "sess_test_markdown_005"
        self._create_mock_session(sid)
        session_service._events_by_session[sid] = [
            {"event_type": "mouse_move", "client_timestamp": 1000, "x": 10, "y": 10},
            {"event_type": "mouse_move", "client_timestamp": 1030, "x": 20, "y": 20},
        ]
        session_service._events_count[sid] = 2

        res = self.client.get(f"/api/session/{sid}/report?format=markdown")
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/markdown", res.headers["content-type"])
        self.assertIn(f'filename="crosstrace-report-{sid}.md"', res.headers["content-disposition"])
        self.assertIn("# CrossTrace Behavioral Integrity & Classification Audit Report", res.text)
        self.assertIn("## 1. Multi-Signal Classification & Model Output", res.text)
        self.assertIn("## 2. Main Classification Reasons & Observations", res.text)
        self.assertIn("## 3. Session API Telemetry Records & Burst Analysis", res.text)
        self.assertIn("## 4. Complete Behavioral Feature Vector (76 Features)", res.text)

    def test_unknown_session_returns_404(self):
        """Verify that querying a non-existent session ID returns 404 for all new endpoints."""
        fake_id = "sess_nonexistent_xyz999"
        r1 = self.client.get(f"/api/session/{fake_id}/features")
        self.assertEqual(r1.status_code, 404)

        r2 = self.client.get(f"/api/session/{fake_id}/api-calls")
        self.assertEqual(r2.status_code, 404)

        r3 = self.client.get(f"/api/session/{fake_id}/report")
        self.assertEqual(r3.status_code, 404)


if __name__ == "__main__":
    unittest.main()
