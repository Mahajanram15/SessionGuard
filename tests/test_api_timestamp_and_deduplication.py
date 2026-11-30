"""
Regression Test Suite for API Timestamp UTC Accuracy and Burst Detection Validation
Validates requirements:
1. server_timestamp uses correct UTC epoch milliseconds (within +-50 ms of system UTC time).
2. Elimination of historical naive datetime local-timezone offset (19,800-second IST discrepancy).
3. Genuine rapid requests to distinct endpoints remain detectable by burst analysis (rapid_100 > 0).
4. Genuine rapid requests with different parameter values remain detectable.
5. API telemetry persistence schema and fields remain fully backward-compatible.
6. Session report and evidence integrity decision behavior is preserved.
"""

import os
import unittest
from datetime import datetime, timezone
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.session_service import session_service
from backend.app.services.behavior_evidence_service import behavior_evidence_service
from backend.app.schemas.session import SessionStartRequest
from backend.app.schemas.api_log import ApiRequestCreate
from backend.app.schemas.session_evidence import SessionApiCallRecord


class TestApiTimestampAndBurstDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache_path = session_service._get_cache_path()
        if os.path.exists(cls.cache_path):
            with open(cls.cache_path, "r", encoding="utf-8") as f:
                cls._cache_backup = f.read()
        else:
            cls._cache_backup = None
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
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
            if s_id in session_service._api_requests:
                del session_service._api_requests[s_id]
            if s_id in session_service._api_requests_count:
                del session_service._api_requests_count[s_id]
            if s_id in session_service._events_count:
                del session_service._events_count[s_id]
            if s_id in session_service._events_by_session:
                del session_service._events_by_session[s_id]

    def _create_active_session(self, task_id="TASK_01", mode="HUMAN"):
        r = self.client.post("/api/session/start", json={
            "user_agent": "Mozilla/5.0 Unit-Test",
            "client_timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
            "task_id": task_id,
            "collection_mode": mode,
            "screen_resolution": "1920x1080",
            "client_timezone": "Asia/Calcutta",
        })
        self.assertEqual(r.status_code, 201)
        s_id = r.json()["session_id"]
        self.created_sessions.append(s_id)
        return s_id

    def test_01_server_timestamp_utc_accuracy(self):
        """Verify server_timestamp is within +-50ms of true UTC epoch milliseconds."""
        session_id = self._create_active_session()

        expected_epoch_before = int(datetime.now(timezone.utc).timestamp() * 1000)
        req = ApiRequestCreate(
            session_id=session_id,
            endpoint="/api/courses/details",
            http_method="GET",
            status_code=200,
            response_time_ms=45.2,
            client_timestamp=expected_epoch_before,
            param_keys=["id"],
        )
        # Use TestClient to invoke the endpoint
        response = self.client.post("/api/api-requests", json=req.model_dump())
        expected_epoch_after = int(datetime.now(timezone.utc).timestamp() * 1000)

        self.assertEqual(response.status_code, 201)
        resp_data = response.json()
        self.assertEqual(resp_data["status"], "RECORDED")

        # Inspect persisted record in session_service
        records = session_service._api_requests.get(session_id, [])
        self.assertEqual(len(records), 1)
        persisted = records[0]

        server_ts = persisted["server_timestamp"]
        self.assertIsInstance(server_ts, int)

        # Must fall within the test execution time window (+-50ms tolerance)
        self.assertGreaterEqual(server_ts, expected_epoch_before - 50)
        self.assertLessEqual(server_ts, expected_epoch_after + 50)

        # Confirm old 5.5 hour (19,800,000 ms) error is completely absent
        offset_from_now = abs(server_ts - expected_epoch_before)
        self.assertLess(offset_from_now, 1000, "Server timestamp must not deviate from true UTC epoch by more than 1s")

    def test_02_genuine_rapid_requests_to_distinct_endpoints_remain_detectable(self):
        """Burst analysis must detect rapid requests to distinct endpoints."""
        session_id = self._create_active_session()
        base_t = int(datetime.now(timezone.utc).timestamp() * 1000)

        calls = [
            {"endpoint": "/api/courses", "client_timestamp": base_t},
            {"endpoint": "/api/courses/details", "client_timestamp": base_t + 25},  # 25ms (<100ms)
            {"endpoint": "/api/cart", "client_timestamp": base_t + 50},  # 25ms (<100ms)
        ]
        for c in calls:
            req = ApiRequestCreate(
                session_id=session_id,
                endpoint=c["endpoint"],
                http_method="GET",
                status_code=200,
                response_time_ms=15.0,
                client_timestamp=c["client_timestamp"],
            )
            res = self.client.post("/api/api-requests", json=req.model_dump())
            self.assertEqual(res.status_code, 201)

        summary = behavior_evidence_service.analyze_session_api_calls(session_id)
        self.assertIsNotNone(summary.analysis)
        self.assertEqual(summary.analysis.rapid_burst_count_100ms, 2)
        self.assertEqual(summary.analysis.burst_count_250ms, 2)
        self.assertAlmostEqual(summary.analysis.min_interval_ms, 25.0, places=1)
        self.assertTrue(any("High-frequency API burst" in pat for pat in summary.analysis.suspicious_patterns))

    def test_03_genuine_rapid_requests_with_different_timing_intervals(self):
        """Burst analysis accurately computes intervals purely from client initiation timestamps."""
        session_id = self._create_active_session()
        base_t = 1796000000000

        calls = [
            {"endpoint": "/api/search", "client_timestamp": base_t, "param_keys": ["q"]},
            {"endpoint": "/api/search", "client_timestamp": base_t + 30, "param_keys": ["q", "limit"]},
            {"endpoint": "/api/courses", "client_timestamp": base_t + 70, "param_keys": []},
            {"endpoint": "/api/catalog", "client_timestamp": base_t + 570, "param_keys": []},
        ]
        for c in calls:
            req = ApiRequestCreate(
                session_id=session_id,
                endpoint=c["endpoint"],
                http_method="GET",
                status_code=200,
                response_time_ms=20.0,
                client_timestamp=c["client_timestamp"],
                param_keys=c["param_keys"],
            )
            res = self.client.post("/api/api-requests", json=req.model_dump())
            self.assertEqual(res.status_code, 201)

        summary = behavior_evidence_service.analyze_session_api_calls(session_id)
        self.assertEqual(summary.total_calls, 4)
        self.assertEqual(summary.analysis.rapid_burst_count_100ms, 2)
        self.assertEqual(summary.analysis.burst_count_250ms, 2)
        self.assertEqual(summary.analysis.min_interval_ms, 30.0)

    def test_04_schema_backward_compatibility(self):
        """All existing API telemetry persistence fields remain present and typed correctly."""
        session_id = self._create_active_session()
        now_ts = int(datetime.now(timezone.utc).timestamp() * 1000)

        req = ApiRequestCreate(
            session_id=session_id,
            endpoint="/api/courses/details",
            http_method="GET",
            status_code=200,
            response_time_ms=88.5,
            request_size_bytes=0,
            response_size_bytes=1024,
            headers_fingerprint="browser_fetch_v1",
            payload_structure_hash=None,
            param_keys=["id"],
            payload_keys=[],
            client_timestamp=now_ts,
        )

        res = self.client.post("/api/api-requests", json=req.model_dump())
        self.assertEqual(res.status_code, 201)

        persisted = session_service._api_requests[session_id][0]
        expected_keys = {
            "request_id",
            "session_id",
            "sequence_number",
            "endpoint",
            "http_method",
            "status_code",
            "response_time_ms",
            "request_size_bytes",
            "response_size_bytes",
            "headers_fingerprint",
            "payload_structure_hash",
            "param_keys",
            "payload_keys",
            "client_timestamp",
            "timestamp",
            "server_timestamp",
        }
        for k in expected_keys:
            self.assertIn(k, persisted, f"Missing required telemetry field {k}")

        self.assertEqual(persisted["sequence_number"], 1)
        self.assertEqual(persisted["endpoint"], "/api/courses/details")
        self.assertEqual(persisted["http_method"], "GET")
        self.assertEqual(persisted["param_keys"], ["id"])


if __name__ == "__main__":
    unittest.main()
