"""
CrossTrace Controlled API Burst Verification Test Suite.
Tests 4 specific temporal request patterns on isolated test sessions:
1. 50ms spacing (rapid burst < 100ms and < 250ms)
2. 150ms spacing (burst < 250ms, but >= 100ms)
3. 500ms spacing (dwell > 250ms)
4. 2000ms spacing (naturally paced human browsing)
"""

import os
import unittest
from datetime import datetime
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.session_service import session_service
from backend.app.services.behavior_evidence_service import behavior_evidence_service, KNOWN_AUTOMATION_UA_TOKENS

class TestControlledApiBursts(unittest.TestCase):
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
        # Strict restoration of original cache to prevent contamination
        if cls._cache_backup is not None:
            with open(cls.cache_path, "w", encoding="utf-8") as f:
                f.write(cls._cache_backup)
        session_service._load_cache()

    def setUp(self):
        self.created_sessions = []

    def tearDown(self):
        # Clean up test sessions
        for sid in self.created_sessions:
            for store in [
                session_service._sessions,
                session_service._events_by_session,
                session_service._events_count,
                session_service._api_requests,
                session_service._api_requests_count,
                session_service._features_by_session,
                session_service._predictions_by_session,
            ]:
                if sid in store:
                    del store[sid]

    def _create_test_session(self, sid: str, mode: str, ua: str = "Mozilla/5.0 Chrome/120.0"):
        session_service._sessions[sid] = {
            "session_id": sid,
            "user_agent": ua,
            "status": "COMPLETED",
            "collection_mode": mode,
            "start_time": "2026-11-29T12:00:00",
            "end_time": "2026-11-29T12:05:00",
        }
        self.created_sessions.append(sid)

    def test_burst_50ms_rapid_requests(self):
        """Scenario 1: Requests spaced ~50ms apart. Must trigger rapid_burst_count_100ms and burst_count_250ms."""
        sid = "sess_test_burst_50ms"
        self._create_test_session(sid, mode="AUTOMATED", ua="Mozilla/5.0 (Bot Script)")

        base_time = 1700000000000
        # 4 requests with exactly 50ms intervals: deltas = [50, 50, 50]
        reqs = []
        for i in range(4):
            reqs.append({
                "request_id": 100 + i,
                "session_id": sid,
                "sequence_number": i + 1,
                "endpoint": "/api/products",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 15.0,
                "client_timestamp": base_time + i * 50,
                "timestamp": f"2026-11-29T12:00:0{i}",
                "param_keys": ["category"],
                "payload_keys": [],
            })
        session_service._api_requests[sid] = reqs
        session_service._api_requests_count[sid] = 4

        # Add minimal events so session is inspectable
        session_service._events_by_session[sid] = [
            {"event_type": "mouse_move", "client_timestamp": base_time + i * 50, "event_data": {"x": 10*i, "y": 10*i, "velocity_px_s": 500.0, "distance_px": 14.14}}
            for i in range(10)
        ]
        session_service._events_count[sid] = 10

        res = self.client.get(f"/api/session/{sid}/api-calls")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        analysis = data["analysis"]

        # Assert intervals and counts
        self.assertEqual(analysis["total_calls"], 4)
        self.assertEqual(analysis["burst_count_250ms"], 3)
        self.assertEqual(analysis["rapid_burst_count_100ms"], 3)
        self.assertEqual(analysis["min_interval_ms"], 50.0)
        self.assertEqual(analysis["mean_interval_ms"], 50.0)
        self.assertTrue(any("High-frequency API burst" in p for p in analysis["suspicious_patterns"]))

        # Report check
        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
        self.assertGreaterEqual(rep["multi_signal_scores"]["frequency_score"], 0.70)
        self.assertTrue(any("burst" in obs.lower() for obs in rep["suspicious_observations"]))

        # Verified consistency: 'Mozilla/5.0 (Bot Script)' matches authoritative signature 'bot script'
        self.assertEqual(rep["classification"], "BOT")
        self.assertEqual(rep["decision"], "BLOCK")
        self.assertGreaterEqual(rep["behavioral_integrity_score"], 0.70)
        self.assertTrue(any("Automated client signature detected" in obs for obs in rep["suspicious_observations"]))

    def test_burst_150ms_moderate_requests(self):
        """Scenario 2: Requests spaced ~150ms apart. Must trigger burst_count_250ms, but NOT rapid_burst_count_100ms."""
        sid = "sess_test_burst_150ms"
        self._create_test_session(sid, mode="AUTOMATED")

        base_time = 1700000000000
        # 4 requests with exactly 150ms intervals: deltas = [150, 150, 150]
        reqs = []
        for i in range(4):
            reqs.append({
                "request_id": 200 + i,
                "session_id": sid,
                "sequence_number": i + 1,
                "endpoint": "/api/search",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 25.0,
                "client_timestamp": base_time + i * 150,
                "timestamp": f"2026-11-29T12:00:0{i}",
                "param_keys": ["q"],
                "payload_keys": [],
            })
        session_service._api_requests[sid] = reqs
        session_service._api_requests_count[sid] = 4
        session_service._events_by_session[sid] = [
            {"event_type": "mouse_move", "client_timestamp": base_time + i * 150, "event_data": {"x": 5*i, "y": 5*i, "velocity_px_s": 200.0, "distance_px": 7.0}}
            for i in range(6)
        ]
        session_service._events_count[sid] = 6

        res = self.client.get(f"/api/session/{sid}/api-calls")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        analysis = data["analysis"]

        self.assertEqual(analysis["total_calls"], 4)
        self.assertEqual(analysis["burst_count_250ms"], 3)
        self.assertEqual(analysis["rapid_burst_count_100ms"], 0)
        self.assertEqual(analysis["min_interval_ms"], 150.0)
        self.assertEqual(analysis["mean_interval_ms"], 150.0)
        self.assertTrue(any("Clustered API burst" in p for p in analysis["suspicious_patterns"]))

    def test_burst_500ms_requests(self):
        """Scenario 3: Requests spaced ~500ms apart. Triggers neither 100ms nor 250ms burst flags."""
        sid = "sess_test_burst_500ms"
        self._create_test_session(sid, mode="HUMAN")

        base_time = 1700000000000
        # 3 requests with 500ms intervals: deltas = [500, 500]
        reqs = []
        for i in range(3):
            reqs.append({
                "request_id": 300 + i,
                "session_id": sid,
                "sequence_number": i + 1,
                "endpoint": f"/api/page_{i}",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 35.0,
                "client_timestamp": base_time + i * 500,
                "timestamp": f"2026-11-29T12:00:0{i}",
                "param_keys": [],
                "payload_keys": [],
            })
        session_service._api_requests[sid] = reqs
        session_service._api_requests_count[sid] = 3
        session_service._events_by_session[sid] = [
            {"event_type": "mouse_move", "client_timestamp": base_time + i * 200, "event_data": {"x": 20*i, "y": 30*i, "velocity_px_s": 150.0, "distance_px": 36.0}}
            for i in range(6)
        ]
        session_service._events_count[sid] = 6

        res = self.client.get(f"/api/session/{sid}/api-calls")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        analysis = data["analysis"]

        self.assertEqual(analysis["total_calls"], 3)
        self.assertEqual(analysis["burst_count_250ms"], 0)
        self.assertEqual(analysis["rapid_burst_count_100ms"], 0)
        self.assertEqual(analysis["min_interval_ms"], 500.0)
        self.assertEqual(analysis["mean_interval_ms"], 500.0)
        self.assertEqual(len(analysis["suspicious_patterns"]), 0)

    def test_naturally_paced_human_requests(self):
        """Scenario 4: Naturally spaced requests (~2000ms). Natural cadence observed."""
        sid = "sess_test_paced_human"
        self._create_test_session(sid, mode="HUMAN")

        base_time = 1700000000000
        # 3 requests with 2000ms intervals: deltas = [2000, 2500]
        deltas = [0, 2000, 4500]
        reqs = []
        for i, dt in enumerate(deltas):
            reqs.append({
                "request_id": 400 + i,
                "session_id": sid,
                "sequence_number": i + 1,
                "endpoint": f"/api/catalog/{i}",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 40.0,
                "client_timestamp": base_time + dt,
                "timestamp": f"2026-11-29T12:00:0{i*2}",
                "param_keys": ["id"],
                "payload_keys": [],
            })
        session_service._api_requests[sid] = reqs
        session_service._api_requests_count[sid] = 3

        # Natural human movement events with organic curvature
        events = []
        for i in range(50):
            events.append({
                "event_type": "mouse_move",
                "client_timestamp": base_time + i * 40 + (i % 3) * 5,
                "event_data": {
                    "x": 100 + i * 5 + (i % 3) * 3,
                    "y": 150 + i * 4 - (i % 4) * 6,
                    "velocity_px_s": 180 + (i % 5) * 20,
                    "distance_px": 8.0,
                }
            })
        events.append({"event_type": "mouse_click", "client_timestamp": base_time + 1900, "event_data": {"x": 250, "y": 300, "button": 0, "time_since_last_click_ms": 1200}})
        events.append({"event_type": "scroll", "client_timestamp": base_time + 2100, "event_data": {"delta_y": 150, "velocity_px_s": 100, "direction": "down"}})
        session_service._events_by_session[sid] = events
        session_service._events_count[sid] = len(events)

        res = self.client.get(f"/api/session/{sid}/api-calls")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        analysis = data["analysis"]

        self.assertEqual(analysis["total_calls"], 3)
        self.assertEqual(analysis["burst_count_250ms"], 0)
        self.assertEqual(analysis["rapid_burst_count_100ms"], 0)
        self.assertEqual(analysis["min_interval_ms"], 2000.0)
        self.assertEqual(analysis["mean_interval_ms"], 2250.0)
        self.assertTrue(any("Paced interaction cadence" in p for p in analysis["human_like_patterns"]))

        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
        self.assertEqual(rep["classification"], "HUMAN")
        self.assertEqual(rep["decision"], "ALLOW")
        self.assertLess(rep["behavioral_integrity_score"], 0.35)

    def test_recognized_user_agent_signatures_trigger_bot(self):
        """Verify each of the 7 authoritative KNOWN_AUTOMATION_UA_TOKENS triggers direct BOT rule and explanation."""
        test_cases = [
            ("sess_ua_headless", "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 HeadlessChrome/120.0", "headlesschrome"),
            ("sess_ua_phantom", "Mozilla/5.0 (Unknown; Linux x86_64) AppleWebKit/538.1 (KHTML, like Gecko) PhantomJS/2.1.1 Safari/538.1", "phantomjs"),
            ("sess_ua_selenium", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Selenium/4.1.0", "selenium"),
            ("sess_ua_puppeteer", "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Puppeteer/21.0.0", "puppeteer"),
            ("sess_ua_auto_script", "Python/3.11 Automated Script Engine/1.0", "automated script"),
            ("sess_ua_bot_script", "Mozilla/5.0 (Bot Script)", "bot script"),
            ("sess_ua_slash_bot", "CustomCrawler Bot/1.0 (+http://example.com/bot)", "bot/"),
        ]

        # Verify collection contents match the frozen approved list
        expected_tokens = ("headlesschrome", "phantomjs", "selenium", "puppeteer", "automated script", "bot script", "bot/")
        self.assertEqual(KNOWN_AUTOMATION_UA_TOKENS, expected_tokens)

        for sid, ua_string, token in test_cases:
            self._create_test_session(sid, mode="AUTOMATED", ua=ua_string)
            # Add minimal events
            session_service._events_by_session[sid] = [
                {"event_type": "mouse_move", "client_timestamp": 1700000000000 + i * 50, "event_data": {"x": 10*i, "y": 10*i, "velocity_px_s": 500.0, "distance_px": 14.14}}
                for i in range(10)
            ]
            session_service._events_count[sid] = 10

            rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
            self.assertEqual(rep["classification"], "BOT", f"Failed for token '{token}' in UA '{ua_string}'")
            self.assertEqual(rep["decision"], "BLOCK", f"Failed decision for token '{token}'")
            self.assertGreaterEqual(rep["behavioral_integrity_score"], 0.70)
            self.assertTrue(
                any("Automated client signature detected in User-Agent header" in obs for obs in rep["suspicious_observations"]),
                f"Missing explanation observation for token '{token}'"
            )

    def test_unrecognized_user_agent_containing_word_bot_no_false_positive(self):
        """Verify that UAs containing the substring 'bot' that are NOT recognized automation tokens do NOT claim signature detection."""
        benign_bot_substring_uas = [
            ("sess_ua_botanical", "Mozilla/5.0 (Windows NT 10.0) BotanicalBrowser/1.0"),
            ("sess_ua_robotics", "Mozilla/5.0 RoboticsLab/2.0 Research"),
            ("sess_ua_cubot", "Mozilla/5.0 (Linux; Android 10; CUBOT_P40) AppleWebKit/537.36"),
        ]

        base_time = 1700000000000
        for sid, ua_string in benign_bot_substring_uas:
            self._create_test_session(sid, mode="HUMAN", ua=ua_string)
            # Natural human motion
            events = []
            for i in range(50):
                events.append({
                    "event_type": "mouse_move",
                    "client_timestamp": base_time + i * 40 + (i % 3) * 5,
                    "event_data": {
                        "x": 100 + i * 5 + (i % 3) * 3,
                        "y": 150 + i * 4 - (i % 4) * 6,
                        "velocity_px_s": 180 + (i % 5) * 20,
                        "distance_px": 8.0,
                    }
                })
            session_service._events_by_session[sid] = events
            session_service._events_count[sid] = len(events)

            rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
            # Must NOT claim automated client signature detection
            self.assertFalse(
                any("Automated client signature detected" in obs for obs in rep["suspicious_observations"]),
                f"False positive signature detection for UA: '{ua_string}'"
            )
            # Should NOT be forced to BOT by User-Agent rule
            self.assertNotEqual(rep["classification"], "BOT")

    def test_ordinary_chrome_user_agent_no_signature(self):
        """Verify standard Chrome browser UA does not trigger automation signature detection."""
        sid = "sess_ua_ordinary_chrome"
        chrome_ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        self._create_test_session(sid, mode="HUMAN", ua=chrome_ua)
        session_service._events_by_session[sid] = [
            {"event_type": "mouse_move", "client_timestamp": 1700000000000 + i * 50, "event_data": {"x": 10*i, "y": 10*i, "velocity_px_s": 200.0, "distance_px": 10.0}}
            for i in range(10)
        ]
        session_service._events_count[sid] = 10

        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
        self.assertFalse(
            any("Automated client signature detected" in obs for obs in rep["suspicious_observations"])
        )

    def test_api_burst_with_ordinary_chrome_ua_preserves_uncertain(self):
        """Verify that 50ms rapid API bursts under an ordinary Chrome UA preserve UNCERTAIN/CHALLENGE behavior."""
        sid = "sess_test_burst_chrome_ua"
        chrome_ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        self._create_test_session(sid, mode="AUTOMATED", ua=chrome_ua)

        base_time = 1700000000000
        reqs = []
        for i in range(4):
            reqs.append({
                "request_id": 500 + i,
                "session_id": sid,
                "sequence_number": i + 1,
                "endpoint": "/api/products",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 15.0,
                "client_timestamp": base_time + i * 50,
                "timestamp": f"2026-11-29T12:00:0{i}",
                "param_keys": ["category"],
                "payload_keys": [],
            })
        session_service._api_requests[sid] = reqs
        session_service._api_requests_count[sid] = 4

        # 10 mouse move events (non-robotic straightness)
        session_service._events_by_session[sid] = [
            {"event_type": "mouse_move", "client_timestamp": base_time + i * 50, "event_data": {"x": 10*i, "y": 10*i, "velocity_px_s": 500.0, "distance_px": 14.14}}
            for i in range(10)
        ]
        session_service._events_count[sid] = 10

        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()

        # Under ordinary Chrome UA: ua_bot_detected is False, no direct UA BOT override
        self.assertFalse(any("Automated client signature detected" in obs for obs in rep["suspicious_observations"]))
        # High API burst frequency is captured
        self.assertGreaterEqual(rep["multi_signal_scores"]["frequency_score"], 0.70)
        self.assertTrue(any("burst" in obs.lower() for obs in rep["suspicious_observations"]))
        # Because UA signature is absent and mouse is not strictly robotic, integrity score is ~0.637 -> UNCERTAIN, CHALLENGE
        self.assertEqual(rep["classification"], "UNCERTAIN")
        self.assertEqual(rep["decision"], "CHALLENGE")
        self.assertAlmostEqual(rep["behavioral_integrity_score"], 0.637, places=2)

    def test_zero_api_zero_ui_preserves_uncertain(self):
        """Verify that zero API calls and zero UI events preserve UNCERTAIN/CHALLENGE."""
        sid = "sess_zero_api_zero_ui"
        self._create_test_session(sid, mode="SYNTHETIC", ua="Mozilla/5.0 Chrome/120.0")
        session_service._api_requests[sid] = []
        session_service._api_requests_count[sid] = 0
        session_service._events_by_session[sid] = []
        session_service._events_count[sid] = 0

        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
        self.assertEqual(rep["classification"], "UNCERTAIN")
        self.assertEqual(rep["decision"], "CHALLENGE")
        self.assertIn("Insufficient interaction telemetry", rep["decision_reason"])

    def test_one_api_zero_ui_preserves_uncertain(self):
        """Verify that 1 API call with zero UI events preserves UNCERTAIN/CHALLENGE and never claims HUMAN."""
        sid = "sess_one_api_zero_ui"
        self._create_test_session(sid, mode="SYNTHETIC", ua="Mozilla/5.0 Chrome/120.0")
        session_service._api_requests[sid] = [{
            "request_id": 1,
            "session_id": sid,
            "sequence_number": 1,
            "endpoint": "/api/products",
            "http_method": "GET",
            "status_code": 200,
            "response_time_ms": 20.0,
            "client_timestamp": 1700000000000,
            "param_keys": [],
            "payload_keys": [],
        }]
        session_service._api_requests_count[sid] = 1
        session_service._events_by_session[sid] = []
        session_service._events_count[sid] = 0

        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
        self.assertEqual(rep["classification"], "UNCERTAIN")
        self.assertEqual(rep["decision"], "CHALLENGE")
        self.assertIn("uncertainty preserved", rep["decision_reason"])
        self.assertNotEqual(rep["classification"], "HUMAN")

    def test_two_api_zero_ui_preserves_uncertain(self):
        """Verify that 2 spaced API calls with zero UI events preserve UNCERTAIN/CHALLENGE and never claims HUMAN."""
        sid = "sess_two_api_zero_ui"
        self._create_test_session(sid, mode="SYNTHETIC", ua="Mozilla/5.0 Chrome/120.0")
        base_t = 1700000000000
        session_service._api_requests[sid] = [
            {
                "request_id": 1,
                "session_id": sid,
                "sequence_number": 1,
                "endpoint": "/api/products",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 20.0,
                "client_timestamp": base_t,
                "param_keys": [],
                "payload_keys": [],
            },
            {
                "request_id": 2,
                "session_id": sid,
                "sequence_number": 2,
                "endpoint": "/api/products/details",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 25.0,
                "client_timestamp": base_t + 2000,
                "param_keys": [],
                "payload_keys": [],
            }
        ]
        session_service._api_requests_count[sid] = 2
        session_service._events_by_session[sid] = []
        session_service._events_count[sid] = 0

        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
        self.assertEqual(rep["classification"], "UNCERTAIN")
        self.assertEqual(rep["decision"], "CHALLENGE")
        self.assertIn("uncertainty preserved", rep["decision_reason"])
        self.assertNotEqual(rep["classification"], "HUMAN")

    def test_three_or_more_api_zero_ui_burst_triggers_bot(self):
        """Verify that 3+ API calls with rapid bursts and zero UI events trigger confirmed BOT detection."""
        sid = "sess_three_api_burst_zero_ui"
        self._create_test_session(sid, mode="AUTOMATED", ua="Mozilla/5.0 Chrome/120.0")
        base_t = 1700000000000
        session_service._api_requests[sid] = [
            {
                "request_id": i + 1,
                "session_id": sid,
                "sequence_number": i + 1,
                "endpoint": "/api/catalog",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 15.0,
                "client_timestamp": base_t + i * 50,
                "param_keys": [],
                "payload_keys": [],
            }
            for i in range(4)
        ]
        session_service._api_requests_count[sid] = 4
        session_service._events_by_session[sid] = []
        session_service._events_count[sid] = 0

        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
        self.assertEqual(rep["classification"], "BOT")
        self.assertEqual(rep["decision"], "BLOCK")
        self.assertGreaterEqual(rep["behavioral_integrity_score"], 0.70)
        self.assertEqual(rep["multi_signal_scores"]["cross_layer_discordance"], 0.85)
        self.assertIn("Repeated rapid API requests", rep["decision_reason"])

    def test_short_human_session_with_one_api_call(self):
        """Verify that short human sessions (<5 events) with 1 API call preserve UNCERTAIN rather than false HUMAN."""
        sid = "sess_short_human_1_api"
        self._create_test_session(sid, mode="HUMAN", ua="Mozilla/5.0 Chrome/120.0")
        base_t = 1700000000000
        session_service._api_requests[sid] = [{
            "request_id": 1,
            "session_id": sid,
            "sequence_number": 1,
            "endpoint": "/api/catalog",
            "http_method": "GET",
            "status_code": 200,
            "response_time_ms": 20.0,
            "client_timestamp": base_t + 200,
            "param_keys": [],
            "payload_keys": [],
        }]
        session_service._api_requests_count[sid] = 1
        session_service._events_by_session[sid] = [
            {"event_type": "mouse_move", "client_timestamp": base_t + 100, "event_data": {"x": 100, "y": 100}},
            {"event_type": "mouse_move", "client_timestamp": base_t + 150, "event_data": {"x": 120, "y": 140}},
            {"event_type": "mouse_click", "client_timestamp": base_t + 200, "event_data": {"x": 120, "y": 140, "target_tag": "A"}},
        ]
        session_service._events_count[sid] = 3

        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
        self.assertEqual(rep["classification"], "UNCERTAIN")
        self.assertEqual(rep["decision"], "CHALLENGE")
        self.assertIn("uncertainty preserved", rep["decision_reason"])
        self.assertNotEqual(rep["classification"], "HUMAN")

    def test_normal_ui_session_with_rapid_api_requests(self):
        """Verify that sessions with normal UI interactions but rapid API bursts preserve UNCERTAIN."""
        sid = "sess_normal_ui_rapid_api"
        self._create_test_session(sid, mode="SYNTHETIC", ua="Mozilla/5.0 Chrome/120.0")
        base_t = 1700000000000

        # 20 natural UI events (motor velocity variance)
        session_service._events_by_session[sid] = [
            {"event_type": "mouse_move", "client_timestamp": base_t + i * 33, "event_data": {"x": 100 + i*5, "y": 100 + i*2, "velocity_px_s": 250.0 + i*15, "distance_px": 12.0}}
            for i in range(20)
        ] + [
            {"event_type": "mouse_click", "client_timestamp": base_t + 700, "event_data": {"x": 200, "y": 140, "target_tag": "BUTTON"}}
        ]
        session_service._events_count[sid] = 21

        # 5 rapid API requests (60ms intervals)
        session_service._api_requests[sid] = [
            {
                "request_id": i + 1,
                "session_id": sid,
                "sequence_number": i + 1,
                "endpoint": "/api/search",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 15.0,
                "client_timestamp": base_t + i * 60,
                "param_keys": ["q"],
                "payload_keys": [],
            }
            for i in range(5)
        ]
        session_service._api_requests_count[sid] = 5

        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
        self.assertEqual(rep["classification"], "UNCERTAIN")
        self.assertEqual(rep["decision"], "CHALLENGE")
        self.assertGreaterEqual(rep["multi_signal_scores"]["frequency_score"], 0.70)
        self.assertGreaterEqual(rep["behavioral_integrity_score"], 0.35)

    def test_normal_ui_session_with_naturally_spaced_api_requests(self):
        """Verify that sessions with normal UI and naturally spaced API requests are classified as HUMAN."""
        sid = "sess_normal_ui_natural_api"
        self._create_test_session(sid, mode="HUMAN", ua="Mozilla/5.0 Chrome/120.0")
        base_t = 1700000000000

        # 25 natural UI events with organic straightness (~0.60) and velocity std
        session_service._events_by_session[sid] = [
            {"event_type": "mouse_move", "client_timestamp": base_t + i * 40, "event_data": {"x": 100 + i*6, "y": 100 + (i**1.1)*4, "velocity_px_s": 350.0 + (i%5)*30, "distance_px": 14.0}}
            for i in range(24)
        ] + [
            {"event_type": "mouse_click", "client_timestamp": base_t + 1000, "event_data": {"x": 250, "y": 200, "target_tag": "BUTTON"}}
        ]
        session_service._events_count[sid] = 25

        # 3 naturally spaced API requests (2000ms intervals)
        session_service._api_requests[sid] = [
            {
                "request_id": i + 1,
                "session_id": sid,
                "sequence_number": i + 1,
                "endpoint": f"/api/product/{i+1}",
                "http_method": "GET",
                "status_code": 200,
                "response_time_ms": 25.0,
                "client_timestamp": base_t + i * 2000,
                "param_keys": ["id"],
                "payload_keys": [],
            }
            for i in range(3)
        ]
        session_service._api_requests_count[sid] = 3

        # Provide natural mouse straightness in features dict
        session_service._features_by_session[sid] = {
            "mouse_path_straightness": 0.55,
            "mouse_std_velocity": 0.08,
            "mouse_event_count": 24.0,
            "click_count": 1.0,
        }

        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()
        self.assertEqual(rep["classification"], "HUMAN")
        self.assertEqual(rep["decision"], "ALLOW")
        self.assertLess(rep["behavioral_integrity_score"], 0.35)
        self.assertIn("Normal correlated behavioral dynamics", rep["decision_reason"])

    def test_cross_layer_discordance_and_explanation_consistency(self):
        """Verify cross-layer discordance calculation and ensure explanation identifies exact trigger without citing low scores."""
        sid = "sess_discordance_consistency"
        self._create_test_session(sid, mode="AUTOMATED", ua="Mozilla/5.0 Chrome/120.0")
        base_t = 1700000000000

        # Rapid headless API calls (4 calls spaced 40ms)
        session_service._api_requests[sid] = [
            {
                "request_id": i + 1,
                "session_id": sid,
                "sequence_number": i + 1,
                "endpoint": "/api/cart/checkout",
                "http_method": "POST",
                "status_code": 200,
                "response_time_ms": 12.0,
                "client_timestamp": base_t + i * 40,
                "param_keys": [],
                "payload_keys": ["token"],
            }
            for i in range(4)
        ]
        session_service._api_requests_count[sid] = 4
        session_service._events_by_session[sid] = []
        session_service._events_count[sid] = 0

        rep = self.client.get(f"/api/session/{sid}/report?format=json").json()

        # Decoupled headless traffic must show discordance 0.85
        self.assertEqual(rep["multi_signal_scores"]["cross_layer_discordance"], 0.85)
        # Reason must explain the trigger (rapid bursts without browser telemetry)
        self.assertIn("Repeated rapid API requests", rep["decision_reason"])
        self.assertNotIn("multi-signal integrity score (0.", rep["decision_reason"])
        # Classification must be BOT with BLOCK
        self.assertEqual(rep["classification"], "BOT")
        self.assertEqual(rep["decision"], "BLOCK")

if __name__ == "__main__":
    unittest.main()
