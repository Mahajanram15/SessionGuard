"""
Tests for Phase 1 Live Telemetry Adapter.

Verifies:
1. Standard SDK event sequence conversion into Phase1ParsedTelemetry.
2. Coordinate and timestamp element-by-element alignment.
3. Click and scroll event mapping and count consistency.
4. Input event order and negative timestamp intervals are preserved.
5. Sorting cannot silently remove negative intervals in the normal adapter path.
6. Fail-closed behavior on sequence breaks:
   - Multiple valid segments are never silently reduced to the longest.
   - A broken session cannot produce apparently valid partial-session features.
   - An uninterrupted session still adapts and extracts all 11 features normally.
   - Click and scroll counts cannot create misleading normalized features for a rejected movement sequence.
7. Strict mode exception enforcement (Phase1MalformedEventError, Phase1MissingFieldError, Phase1SequenceBreakError).
8. Empty session handling and integration with extract_phase1_features.
"""

import unittest
import numpy as np
from typing import List, Dict, Any

from ml.features.phase1_live_adapter import (
    Phase1LiveAdapter,
    Phase1LiveAdapterError,
    Phase1MalformedEventError,
    Phase1MissingFieldError,
    Phase1SequenceBreakError,
    adapt_live_events_to_phase1_telemetry,
)
from ml.features.phase1_extractor import extract_phase1_features, PHASE1_FEATURE_NAMES


class TestPhase1LiveAdapter(unittest.TestCase):
    def setUp(self):
        self.session_id = "test_live_session_001"
        self.sample_sdk_events: List[Dict[str, Any]] = [
            {
                "event_type": "mouse_move",
                "client_timestamp": 1000,
                "event_data": {"x": 100, "y": 200, "distance_px": 0.0, "time_delta_ms": 0},
            },
            {
                "event_type": "mouse_move",
                "client_timestamp": 1033,
                "event_data": {"x": 105, "y": 208, "distance_px": 9.4, "time_delta_ms": 33},
            },
            {
                "event_type": "mouse_click",
                "client_timestamp": 1050,
                "event_data": {"x": 105, "y": 208, "button": 0, "click_type": "single"},
            },
            {
                "event_type": "mouse_move",
                "client_timestamp": 1066,
                "event_data": {"x": 112, "y": 215, "distance_px": 9.9, "time_delta_ms": 33},
            },
            {
                "event_type": "scroll",
                "client_timestamp": 1100,
                "event_data": {"scroll_x": 0, "scroll_y": 120, "delta_y": 50, "direction": "down"},
            },
            {
                "event_type": "key_meta",
                "client_timestamp": 1150,
                "event_data": {"dwell_ms": 85, "flight_ms": 120, "is_backspace": False},
            },
            {
                "event_type": "mouse_move",
                "client_timestamp": 1166,
                "event_data": {"x": 120, "y": 220, "distance_px": 9.4, "time_delta_ms": 100},
            },
        ]

    def test_standard_sdk_event_adaptation(self):
        telemetry = adapt_live_events_to_phase1_telemetry(
            events=self.sample_sdk_events,
            session_id=self.session_id,
        )

        self.assertEqual(telemetry.session_id, self.session_id)
        # Should have exactly 4 mouse moves
        self.assertEqual(len(telemetry.coords), 4)
        self.assertEqual(len(telemetry.timestamps), 4)
        self.assertEqual(telemetry.n_moves, 4)

        # Verify coordinates and timestamps
        self.assertEqual(telemetry.coords[0], (100, 200))
        self.assertEqual(telemetry.coords[1], (105, 208))
        self.assertEqual(telemetry.coords[2], (112, 215))
        self.assertEqual(telemetry.coords[3], (120, 220))
        self.assertEqual(telemetry.timestamps, [1000, 1033, 1066, 1166])

        # Verify clicks and scrolls
        self.assertEqual(telemetry.n_clicks, 1)
        self.assertEqual(telemetry.clicks[0].button, "l")
        self.assertEqual(telemetry.n_scrolls, 1)
        self.assertEqual(telemetry.scrolls[0].magnitude, 50.0)

        # Verify diagnostics
        self.assertEqual(telemetry.diagnostics["status"], "OK")
        self.assertTrue(telemetry.diagnostics["is_suitable_for_extraction"])
        self.assertEqual(telemetry.diagnostics["mouse_move_count"], 4)
        self.assertEqual(telemetry.diagnostics["mouse_click_count"], 1)
        self.assertEqual(telemetry.diagnostics["scroll_count"], 1)
        self.assertEqual(telemetry.diagnostics["other_event_count"], 1)  # key_meta
        self.assertEqual(telemetry.diagnostics["malformed_event_count"], 0)
        self.assertFalse(telemetry.diagnostics["has_sequence_break"])
        self.assertEqual(telemetry.diagnostics["total_movement_segments"], 1)
        self.assertFalse(telemetry.diagnostics["sorting_applied"])

    def test_button_mapping_variations(self):
        click_events = [
            {"event_type": "mouse_click", "client_timestamp": 1000, "event_data": {"button": 0}},
            {"event_type": "mouse_click", "client_timestamp": 1010, "event_data": {"button": 1}},
            {"event_type": "mouse_click", "client_timestamp": 1020, "event_data": {"button": 2}},
            {"event_type": "mouse_click", "client_timestamp": 1030, "event_data": {"button": "right"}},
            {"event_type": "mouse_click", "client_timestamp": 1040, "event_data": {"button": "middle"}},
        ]
        telemetry = adapt_live_events_to_phase1_telemetry(click_events, session_id="clicks_test")
        self.assertEqual(telemetry.n_clicks, 5)
        buttons = [c.button for c in telemetry.clicks]
        self.assertEqual(buttons, ["l", "m", "r", "r", "m"])

    def test_duplicate_and_negative_timestamps_preserved(self):
        # In-sequence events with duplicate timestamp and clock regression
        events = [
            {"event_type": "mouse_move", "client_timestamp": 1000, "event_data": {"x": 10, "y": 10}},
            {"event_type": "mouse_move", "client_timestamp": 1000, "event_data": {"x": 12, "y": 12}},  # dt = 0
            {"event_type": "mouse_move", "client_timestamp": 990, "event_data": {"x": 15, "y": 15}},   # dt = -10
            {"event_type": "mouse_move", "client_timestamp": 1050, "event_data": {"x": 15, "y": 15}},  # dx=0, dy=0
        ]
        telemetry = adapt_live_events_to_phase1_telemetry(events, session_id="ts_test", sort_chronologically=False)
        self.assertEqual(telemetry.timestamps, [1000, 1000, 990, 1050])
        self.assertEqual(telemetry.diagnostics["duplicate_dt_count"], 1)
        self.assertEqual(telemetry.diagnostics["negative_dt_count"], 1)
        self.assertEqual(telemetry.diagnostics["zero_dist_count"], 1)
        self.assertTrue(telemetry.diagnostics["has_negative_interval"])
        self.assertFalse(telemetry.diagnostics["sorting_applied"])

    def test_input_order_and_negative_intervals_preserved_in_normal_path(self):
        """
        Verify that the normal Phase 1 live-adaptation path (default arguments)
        strictly preserves arrival order, preserving negative delta-t intervals.
        """
        events = [
            {"event_type": "mouse_move", "client_timestamp": 2000, "event_data": {"x": 10, "y": 10}},
            {"event_type": "mouse_move", "client_timestamp": 1950, "event_data": {"x": 20, "y": 20}},  # dt = -50
            {"event_type": "mouse_move", "client_timestamp": 2100, "event_data": {"x": 30, "y": 30}},  # dt = +150
        ]

        # Call via convenience function with default arguments
        tel1 = adapt_live_events_to_phase1_telemetry(events, session_id="order_test_1")
        self.assertEqual(tel1.timestamps, [2000, 1950, 2100])
        self.assertEqual(tel1.coords, [(10, 10), (20, 20), (30, 30)])
        self.assertEqual(tel1.diagnostics["negative_dt_count"], 1)
        self.assertTrue(tel1.diagnostics["has_negative_interval"])
        self.assertFalse(tel1.diagnostics["sorting_applied"])

        # Call via Phase1LiveAdapter.adapt class wrapper with default arguments
        tel2 = Phase1LiveAdapter.adapt(events, session_id="order_test_2")
        self.assertEqual(tel2.timestamps, [2000, 1950, 2100])
        self.assertEqual(tel2.diagnostics["negative_dt_count"], 1)
        self.assertTrue(tel2.diagnostics["has_negative_interval"])
        self.assertFalse(tel2.diagnostics["sorting_applied"])

        # Verify negative delta-t is directly observable by the extractor diagnostics
        rec = extract_phase1_features(tel1, d_jump=79.0)
        self.assertEqual(rec.diagnostics["negative_dt_count"], 1)

    def test_sorting_cannot_silently_remove_negative_intervals_in_normal_path(self):
        """
        Verify that sorting cannot happen silently:
        - In the normal path, sorting is strictly disabled and negative intervals remain.
        - Sorting only happens when sort_chronologically=True is explicitly passed,
          and that explicit override is recorded in diagnostics.
        """
        events = [
            {"event_type": "mouse_move", "client_timestamp": 3000, "event_data": {"x": 50, "y": 50}},
            {"event_type": "mouse_move", "client_timestamp": 2500, "event_data": {"x": 60, "y": 60}},  # dt = -500
        ]

        # Normal path: NOT sorted
        tel_normal = adapt_live_events_to_phase1_telemetry(events, session_id="normal_path")
        self.assertEqual(tel_normal.timestamps, [3000, 2500])
        self.assertEqual(tel_normal.diagnostics["negative_dt_count"], 1)
        self.assertFalse(tel_normal.diagnostics["sorting_applied"])

        # Explicit override: sorted, with explicit diagnostic flags
        tel_sorted = adapt_live_events_to_phase1_telemetry(events, session_id="sorted_path", sort_chronologically=True)
        self.assertEqual(tel_sorted.timestamps, [2500, 3000])
        self.assertEqual(tel_sorted.coords, [(60, 60), (50, 50)])
        self.assertEqual(tel_sorted.diagnostics["negative_dt_count"], 0)
        self.assertTrue(tel_sorted.diagnostics["sorting_applied"])
        self.assertTrue(tel_sorted.diagnostics["chronologically_sorted"])

    def test_multiple_valid_segments_never_reduced_to_longest(self):
        """
        Requirement 5.1: Multiple valid segments are NEVER silently reduced to the longest.
        Instead, the session is marked unsuitable for extraction (fail-closed) and
        all valid segments are preserved in diagnostics for audit/inspection.
        """
        events = [
            # Segment A: 3 valid moves near (10, 10)
            {"event_type": "mouse_move", "client_timestamp": 1000, "event_data": {"x": 10, "y": 10}},
            {"event_type": "mouse_move", "client_timestamp": 1016, "event_data": {"x": 15, "y": 15}},
            {"event_type": "mouse_move", "client_timestamp": 1032, "event_data": {"x": 20, "y": 20}},
            # Malformed movement event (missing x coordinate)
            {"event_type": "mouse_move", "client_timestamp": 1048, "event_data": {"x": None, "y": 25}},
            # Segment B: 12 valid moves near (500, 500)
        ]
        for i in range(12):
            events.append({
                "event_type": "mouse_move",
                "client_timestamp": 2000 + i * 16,
                "event_data": {"x": 500 + i * 5, "y": 500 + i * 5},
            })

        telemetry = adapt_live_events_to_phase1_telemetry(events, session_id="no_longest_reduction", strict=False)

        # Must NOT silently select the 12 moves of Segment B
        self.assertEqual(len(telemetry.coords), 0)
        self.assertEqual(len(telemetry.timestamps), 0)
        self.assertEqual(telemetry.n_moves, 0)

        # Must mark the session as unsuitable for extraction and record sequence break
        self.assertFalse(telemetry.diagnostics["is_suitable_for_extraction"])
        self.assertEqual(telemetry.diagnostics["status"], "REJECTED_SEQUENCE_BREAK")
        self.assertTrue(telemetry.diagnostics["has_sequence_break"])
        self.assertEqual(telemetry.diagnostics["sequence_break_count"], 1)
        self.assertEqual(telemetry.diagnostics["total_movement_segments"], 2)
        self.assertEqual(telemetry.diagnostics["segment_lengths"], [3, 12])

        # Both valid segments must be preserved in diagnostics for inspection
        valid_segs = telemetry.diagnostics["valid_segments"]
        self.assertEqual(len(valid_segs), 2)
        self.assertEqual(valid_segs[0]["length"], 3)
        self.assertEqual(valid_segs[1]["length"], 12)
        self.assertEqual(valid_segs[0]["coords"][0], (10, 10))
        self.assertEqual(valid_segs[1]["coords"][0], (500, 500))

    def test_broken_session_cannot_produce_valid_partial_session_features(self):
        """
        Requirement 5.2: A broken session cannot produce apparently valid partial-session features.
        All 11 features must evaluate strictly to NaN.
        """
        events = [
            {"event_type": "mouse_move", "client_timestamp": 1000, "event_data": {"x": 10, "y": 10}},
            {"event_type": "mouse_move", "client_timestamp": 1016, "event_data": {"x": 15, "y": 15}},
            {"event_type": "mouse_move", "client_timestamp": 1032, "event_data": {"x": None, "y": 20}},  # broken!
        ]
        for i in range(15):
            events.append({
                "event_type": "mouse_move",
                "client_timestamp": 2000 + i * 16,
                "event_data": {"x": 100 + i * 5, "y": 100 + i * 5},
            })

        telemetry = adapt_live_events_to_phase1_telemetry(events, session_id="broken_session_test", strict=False)
        self.assertEqual(telemetry.n_moves, 0)
        self.assertFalse(telemetry.diagnostics["is_suitable_for_extraction"])

        # Extract features: every single feature must be NaN
        rec = extract_phase1_features(telemetry, d_jump=79.0)
        self.assertEqual(rec.session_id, "broken_session_test")
        for fname in PHASE1_FEATURE_NAMES:
            self.assertTrue(
                np.isnan(rec.features[fname]),
                f"Feature {fname} should be NaN for broken session, got {rec.features[fname]}"
            )

    def test_uninterrupted_session_extracts_normally(self):
        """
        Requirement 5.3: An uninterrupted session still adapts and extracts all 11 features normally.
        """
        events = []
        for i in range(15):
            events.append({
                "event_type": "mouse_move",
                "client_timestamp": 1000 + i * 33,
                "event_data": {"x": 100 + i * 5, "y": 200 + (i % 3) * 4},
            })
        events.append({
            "event_type": "mouse_click",
            "client_timestamp": 1200,
            "event_data": {"button": 0},
        })
        events.append({
            "event_type": "scroll",
            "client_timestamp": 1300,
            "event_data": {"delta_y": 100},
        })

        telemetry = Phase1LiveAdapter.adapt(events, session_id="uninterrupted_session")
        self.assertEqual(telemetry.n_moves, 15)
        self.assertEqual(telemetry.n_clicks, 1)
        self.assertEqual(telemetry.n_scrolls, 1)
        self.assertTrue(telemetry.diagnostics["is_suitable_for_extraction"])
        self.assertEqual(telemetry.diagnostics["status"], "OK")
        self.assertFalse(telemetry.diagnostics["has_sequence_break"])

        # Extract Phase 1 features
        rec = extract_phase1_features(telemetry, d_jump=79.006329)
        self.assertAlmostEqual(rec.features["clicks_per_1000_moves"], 1000.0 / 15.0, places=3)
        self.assertAlmostEqual(rec.features["scrolls_per_1000_moves"], 1000.0 / 15.0, places=3)
        self.assertFalse(np.isnan(rec.features["step_dist_median"]))
        self.assertGreater(rec.features["step_dist_median"], 0.0)

    def test_clicks_and_scrolls_cannot_create_misleading_normalized_features_on_rejected_session(self):
        """
        Requirement 5.4: Click and scroll counts cannot create misleading normalized features
        for a rejected movement sequence.
        """
        events = [
            {"event_type": "mouse_move", "client_timestamp": 1000, "event_data": {"x": 10, "y": 10}},
            {"event_type": "mouse_move", "client_timestamp": 1016, "event_data": {"x": None, "y": 15}},  # broken!
            {"event_type": "mouse_move", "client_timestamp": 1032, "event_data": {"x": 20, "y": 20}},
            {"event_type": "mouse_click", "client_timestamp": 1050, "event_data": {"button": 0}},
            {"event_type": "mouse_click", "client_timestamp": 1060, "event_data": {"button": 1}},
            {"event_type": "scroll", "client_timestamp": 1070, "event_data": {"delta_y": 50}},
        ]

        telemetry = adapt_live_events_to_phase1_telemetry(events, session_id="misleading_prevention", strict=False)

        # Clicks and scrolls are preserved in telemetry records
        self.assertEqual(telemetry.n_clicks, 2)
        self.assertEqual(telemetry.n_scrolls, 1)

        # But movements are rejected (n_moves == 0)
        self.assertEqual(telemetry.n_moves, 0)
        self.assertFalse(telemetry.diagnostics["is_suitable_for_extraction"])

        # When evaluated by the extractor, normalized rates must NOT be 1000 * 2 / 1 = 2000!
        # Because n_moves == 0 < N_min (1), both must evaluate strictly to NaN.
        rec = extract_phase1_features(telemetry, d_jump=79.0)
        self.assertTrue(np.isnan(rec.features["clicks_per_1000_moves"]))
        self.assertTrue(np.isnan(rec.features["scrolls_per_1000_moves"]))

    def test_explicit_sequence_break_marker_event(self):
        """
        Verify that explicit sequence-break marker events are recognized,
        causing fail-closed rejection in non-strict mode and Phase1SequenceBreakError in strict mode.
        """
        events = [
            {"event_type": "mouse_move", "client_timestamp": 1000, "event_data": {"x": 10, "y": 10}},
            {"event_type": "sequence_break", "client_timestamp": 1050, "event_data": {}},
            {"event_type": "mouse_move", "client_timestamp": 2000, "event_data": {"x": 200, "y": 200}},
        ]

        # Non-strict mode: fail-closed rejection, segments preserved in diagnostics
        telemetry = adapt_live_events_to_phase1_telemetry(events, session_id="explicit_break_test", strict=False)
        self.assertTrue(telemetry.diagnostics["has_sequence_break"])
        self.assertEqual(telemetry.diagnostics["status"], "REJECTED_SEQUENCE_BREAK")
        self.assertFalse(telemetry.diagnostics["is_suitable_for_extraction"])
        self.assertEqual(len(telemetry.coords), 0)
        self.assertEqual(telemetry.diagnostics["total_movement_segments"], 2)

        # Strict mode: raises Phase1SequenceBreakError
        with self.assertRaises(Phase1SequenceBreakError):
            adapt_live_events_to_phase1_telemetry(events, session_id="explicit_break_strict", strict=True)

    def test_malformed_event_handling_strict_and_non_strict(self):
        bad_events = [
            # Missing coordinates
            {"event_type": "mouse_move", "client_timestamp": 1000, "event_data": {"speed": 50}},
            # Non-numeric timestamp
            {"event_type": "mouse_move", "client_timestamp": "invalid_ts", "event_data": {"x": 10, "y": 10}},
            # NaN coordinates
            {"event_type": "mouse_move", "client_timestamp": 1020, "event_data": {"x": float("nan"), "y": 10}},
            # Valid event
            {"event_type": "mouse_move", "client_timestamp": 1030, "event_data": {"x": 15, "y": 20}},
        ]

        # Non-strict mode: fails closed due to malformations, records segments and breaks in diagnostics
        telemetry = adapt_live_events_to_phase1_telemetry(bad_events, session_id="err_test", strict=False)
        self.assertEqual(len(telemetry.coords), 0)
        self.assertFalse(telemetry.diagnostics["is_suitable_for_extraction"])
        self.assertEqual(telemetry.diagnostics["status"], "REJECTED_SEQUENCE_BREAK")
        self.assertEqual(telemetry.diagnostics["malformed_event_count"], 3)
        self.assertEqual(len(telemetry.diagnostics["malformed_events"]), 3)
        self.assertEqual(len(telemetry.diagnostics["valid_segments"]), 1)
        self.assertEqual(telemetry.diagnostics["valid_segments"][0]["coords"], [(15, 20)])

        # Strict mode: raises exception on the first malformed event
        with self.assertRaises(Phase1MalformedEventError):
            adapt_live_events_to_phase1_telemetry(bad_events, session_id="err_test", strict=True)

    def test_missing_event_type_strict_mode(self):
        with self.assertRaises(Phase1MissingFieldError):
            adapt_live_events_to_phase1_telemetry(
                [{"client_timestamp": 1000, "event_data": {"x": 1, "y": 2}}],
                session_id="missing_type",
                strict=True,
            )

    def test_empty_session_handling(self):
        telemetry = adapt_live_events_to_phase1_telemetry([], session_id="empty_sess")
        self.assertEqual(telemetry.session_id, "empty_sess")
        self.assertEqual(telemetry.coords, [])
        self.assertEqual(telemetry.timestamps, [])
        self.assertEqual(telemetry.clicks, [])
        self.assertEqual(telemetry.scrolls, [])
        self.assertEqual(telemetry.n_moves, 0)
        self.assertEqual(telemetry.n_clicks, 0)
        self.assertEqual(telemetry.n_scrolls, 0)
        self.assertTrue(telemetry.diagnostics["is_suitable_for_extraction"])
        self.assertEqual(telemetry.diagnostics["status"], "EMPTY_MOVEMENTS")

        # Feeding empty telemetry to extract_phase1_features must return all NaNs
        rec = extract_phase1_features(telemetry, d_jump=79.006329)
        self.assertEqual(rec.session_id, "empty_sess")
        for fname in PHASE1_FEATURE_NAMES:
            self.assertTrue(np.isnan(rec.features[fname]))

    def test_end_to_end_extraction_from_adapted_telemetry(self):
        """Backward-compatible alias verifying uninterrupted session end-to-end extraction."""
        self.test_uninterrupted_session_extracts_normally()


if __name__ == "__main__":
    unittest.main()
