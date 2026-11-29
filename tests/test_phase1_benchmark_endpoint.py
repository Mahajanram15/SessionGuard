"""
Tests for Phase 1 Live Telemetry Benchmark Endpoint:
GET /api/benchmark/phase1/{session_id}

Verifies:
1. Valid uninterrupted session benchmark extraction.
2. Malformed movement sequence fail-closed rejection (no partial-session features returned).
3. Unknown session ID returns HTTP 404.
4. Empty session produces clean N_min gated null features.
5. Absolute isolation: zero model inference (Experiment A/B) or risk_service invocation.
6. Existing telemetry endpoints, risk scoring, and model status remain completely unaffected.
"""

import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.session_service import session_service
from backend.app.schemas.phase1_benchmark import (
    PHASE1_TRAINING_D_JUMP,
    BENCHMARK_DISCLAIMER,
    BENCHMARK_DISTRIBUTION_WARNING,
)
from ml.features.phase1_extractor import PHASE1_FEATURE_NAMES


class TestPhase1BenchmarkEndpoint(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def _create_session(self, mode: str = "HUMAN", task_id: str = "TASK_01") -> str:
        res = self.client.post("/api/session/start", json={
            "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BenchmarkTest",
            "client_timestamp": 1000,
            "collection_mode": mode,
            "task_id": task_id,
        })
        self.assertEqual(res.status_code, 201)
        return res.json()["session_id"]

    def _ingest_events(self, session_id: str, events: list):
        res = self.client.post("/api/behavior/events", json={
            "session_id": session_id,
            "events": events,
        })
        self.assertEqual(res.status_code, 202)
        return res.json()

    def test_valid_uninterrupted_session_benchmark(self):
        """
        Verify that a valid uninterrupted session extracts the 11 frozen features
        with frozen training D_jump, observation counts, and benchmark metadata.
        """
        sess_id = self._create_session()
        events = []
        for i in range(15):
            events.append({
                "session_id": sess_id,
                "task_id": "TASK_01",
                "event_type": "mouse_move",
                "client_timestamp": 1000 + i * 33,
                "sequence_number": i + 1,
                "event_data": {
                    "x": 100 + i * 5,
                    "y": 200 + i * 5,
                    "distance_px": 7.07,
                    "time_delta_ms": 33,
                    "velocity_px_s": 214.2,
                    "acceleration_px_s2": 0.0,
                    "angle_degrees": 45.0,
                    "direction_change_deg": 0.0,
                },
            })
        events.append({
            "session_id": sess_id,
            "task_id": "TASK_01",
            "event_type": "mouse_click",
            "client_timestamp": 1550,
            "sequence_number": 16,
            "event_data": {"x": 175, "y": 275, "button": 0, "click_type": "single"},
        })
        events.append({
            "session_id": sess_id,
            "task_id": "TASK_01",
            "event_type": "scroll",
            "client_timestamp": 1600,
            "sequence_number": 17,
            "event_data": {"scroll_x": 0, "scroll_y": 100, "delta_x": 0, "delta_y": 100},
        })

        self._ingest_events(sess_id, events)

        res = self.client.get(f"/api/benchmark/phase1/{sess_id}")
        self.assertEqual(res.status_code, 200)
        data = res.json()

        # Contract verification
        self.assertEqual(data["session_id"], sess_id)
        self.assertTrue(data["is_suitable_for_extraction"])
        self.assertEqual(data["status"], "OK")
        self.assertIsNone(data["rejection_reason"])
        self.assertEqual(data["benchmark_disclaimer"], BENCHMARK_DISCLAIMER)

        # Feature verification
        features = data["features"]
        self.assertIsNotNone(features)
        self.assertEqual(len(features), 11)
        for fname in PHASE1_FEATURE_NAMES:
            self.assertIn(fname, features)

        # Rates: 1 click / 15 moves * 1000 = 66.666667
        self.assertAlmostEqual(features["clicks_per_1000_moves"], 66.666667, places=3)
        self.assertAlmostEqual(features["scrolls_per_1000_moves"], 66.666667, places=3)
        self.assertAlmostEqual(features["step_dist_median"], 7.071068, places=3)
        self.assertEqual(features["iei_median"], 33.0)
        # iei_p95 and speed_p95 are null below N_min = 100
        self.assertIsNone(features["iei_p95"])
        self.assertIsNone(features["speed_p95"])

        # Observation counts
        counts = data["observation_counts"]
        self.assertIsNotNone(counts)
        self.assertEqual(counts["n_moves"], 15)
        self.assertEqual(counts["n_clicks"], 1)
        self.assertEqual(counts["n_scrolls"], 1)
        self.assertEqual(counts["n_bounded_distances"], 14)

        # Metadata & safety boundaries
        meta = data["metadata"]
        self.assertEqual(meta["d_jump_applied"], PHASE1_TRAINING_D_JUMP)
        self.assertFalse(meta["production_inference_invoked"])
        self.assertFalse(meta["model_score_returned"])
        self.assertFalse(meta["security_decision_returned"])
        self.assertEqual(meta["distribution_warning"], BENCHMARK_DISTRIBUTION_WARNING)

        # Confirm NO probability, score, or classification in top-level response
        self.assertNotIn("probability_automated", data)
        self.assertNotIn("bot_probability", data)
        self.assertNotIn("predicted_class", data)
        self.assertNotIn("risk_score", data)

    def test_malformed_movement_sequence_rejected_fail_closed(self):
        """
        Verify that a malformed movement sequence fails closed:
        - returns rejected status and diagnostics
        - returns NO feature vector (features is None)
        - preserves disjoint valid segments in diagnostics for inspection
        """
        sess_id = self._create_session()
        events = [
            # Segment A: 3 valid moves
            {
                "session_id": sess_id,
                "task_id": "TASK_01",
                "event_type": "mouse_move",
                "client_timestamp": 1000,
                "sequence_number": 1,
                "event_data": {"x": 10, "y": 10},
            },
            {
                "session_id": sess_id,
                "task_id": "TASK_01",
                "event_type": "mouse_move",
                "client_timestamp": 1016,
                "sequence_number": 2,
                "event_data": {"x": 15, "y": 15},
            },
            {
                "session_id": sess_id,
                "task_id": "TASK_01",
                "event_type": "mouse_move",
                "client_timestamp": 1032,
                "sequence_number": 3,
                "event_data": {"x": 20, "y": 20},
            },
            # Malformed movement event (missing x coordinate)
            {
                "session_id": sess_id,
                "task_id": "TASK_01",
                "event_type": "mouse_move",
                "client_timestamp": 1048,
                "sequence_number": 4,
                "event_data": {"y": 25},
            },
            # Segment B: 3 valid moves
            {
                "session_id": sess_id,
                "task_id": "TASK_01",
                "event_type": "mouse_move",
                "client_timestamp": 1064,
                "sequence_number": 5,
                "event_data": {"x": 30, "y": 30},
            },
            {
                "session_id": sess_id,
                "task_id": "TASK_01",
                "event_type": "mouse_move",
                "client_timestamp": 1080,
                "sequence_number": 6,
                "event_data": {"x": 35, "y": 35},
            },
            {
                "session_id": sess_id,
                "task_id": "TASK_01",
                "event_type": "mouse_move",
                "client_timestamp": 1096,
                "sequence_number": 7,
                "event_data": {"x": 40, "y": 40},
            },
        ]

        self._ingest_events(sess_id, events)

        res = self.client.get(f"/api/benchmark/phase1/{sess_id}")
        self.assertEqual(res.status_code, 200)
        data = res.json()

        self.assertEqual(data["session_id"], sess_id)
        self.assertFalse(data["is_suitable_for_extraction"])
        self.assertEqual(data["status"], "REJECTED_SEQUENCE_BREAK")
        self.assertIsNotNone(data["rejection_reason"])

        # Crucial safety check: NO features or observation counts returned
        self.assertIsNone(data["features"])
        self.assertIsNone(data["observation_counts"])

        # Diagnostics must preserve sequence break details and valid segments
        diag = data["diagnostics"]
        self.assertTrue(diag["has_sequence_break"])
        self.assertEqual(diag["sequence_break_count"], 1)
        self.assertEqual(diag["total_movement_segments"], 2)
        self.assertEqual(diag["segment_lengths"], [3, 3])
        self.assertEqual(len(diag["valid_segments"]), 2)

    def test_unknown_session_id_returns_404(self):
        """
        Verify that requesting an unknown session ID returns standard HTTP 404.
        """
        res = self.client.get("/api/benchmark/phase1/sess_nonexistent_xyz999")
        self.assertEqual(res.status_code, 404)
        self.assertIn("not found", res.json()["detail"].lower())

    def test_empty_session_handling(self):
        """
        Verify that an empty session (zero events) adapts cleanly:
        is_suitable_for_extraction is True, status is EMPTY_MOVEMENTS,
        and all 11 features evaluate to null under N_min gating.
        """
        sess_id = self._create_session()
        # No events ingested

        res = self.client.get(f"/api/benchmark/phase1/{sess_id}")
        self.assertEqual(res.status_code, 200)
        data = res.json()

        self.assertEqual(data["session_id"], sess_id)
        self.assertTrue(data["is_suitable_for_extraction"])
        self.assertEqual(data["status"], "EMPTY_MOVEMENTS")
        self.assertIsNone(data["rejection_reason"])

        # Features dictionary is present, but every feature is null (N_min gating)
        features = data["features"]
        self.assertIsNotNone(features)
        for fname in PHASE1_FEATURE_NAMES:
            self.assertIsNone(features[fname])

        counts = data["observation_counts"]
        self.assertIsNotNone(counts)
        self.assertEqual(counts["n_moves"], 0)
        self.assertEqual(counts["n_clicks"], 0)
        self.assertEqual(counts["n_scrolls"], 0)

    def test_no_model_inference_or_risk_service_invoked(self):
        """
        Verify absolute isolation: the benchmark endpoint must NOT invoke
        ml_inference_service, model prediction, or risk_service.
        """
        sess_id = self._create_session()
        events = [
            {
                "session_id": sess_id,
                "task_id": "TASK_01",
                "event_type": "mouse_move",
                "client_timestamp": 1000 + i * 33,
                "sequence_number": i + 1,
                "event_data": {"x": 100 + i * 5, "y": 100 + i * 5},
            }
            for i in range(12)
        ]
        self._ingest_events(sess_id, events)

        with patch("backend.app.services.ml_inference_service.ml_inference_service.predict_from_feature_dict") as mock_ml, \
             patch("backend.app.services.risk_service.risk_service.get_risk_score") as mock_risk:

            res = self.client.get(f"/api/benchmark/phase1/{sess_id}")
            self.assertEqual(res.status_code, 200)

            mock_ml.assert_not_called()
            mock_risk.assert_not_called()

        data = res.json()
        self.assertFalse(data["metadata"]["production_inference_invoked"])
        self.assertFalse(data["metadata"]["model_score_returned"])
        self.assertFalse(data["metadata"]["security_decision_returned"])

    def test_existing_telemetry_and_risk_behavior_unchanged(self):
        """
        Verify that the new benchmark endpoint does not alter existing
        telemetry ingestion, risk scoring, or model status endpoints.
        """
        sess_id = self._create_session()
        events = [
            {
                "session_id": sess_id,
                "task_id": "TASK_01",
                "event_type": "mouse_move",
                "client_timestamp": 1000 + i * 33,
                "sequence_number": i + 1,
                "event_data": {"x": 100 + i * 5, "y": 100 + i * 5},
            }
            for i in range(12)
        ]
        self._ingest_events(sess_id, events)

        # Call existing risk endpoint
        risk_res = self.client.get(f"/api/risk/{sess_id}")
        self.assertEqual(risk_res.status_code, 200)
        risk_data = risk_res.json()
        self.assertEqual(risk_data["session_id"], sess_id)
        self.assertIn("behavioral_integrity_score", risk_data)
        self.assertIn("decision", risk_data)

        # Call existing explanation endpoint
        expl_res = self.client.get(f"/api/explanation/{sess_id}")
        self.assertEqual(expl_res.status_code, 200)

        # Call existing model status endpoint
        status_res = self.client.get("/api/model/status")
        self.assertEqual(status_res.status_code, 200)
        self.assertIn("active_model", status_res.json())


if __name__ == "__main__":
    unittest.main()
