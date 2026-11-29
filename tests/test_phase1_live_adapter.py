"""
Tests for Phase 1 Live Telemetry Adapter.

Verifies:
1. Standard SDK event sequence conversion into Phase1ParsedTelemetry.
2. Coordinate and timestamp element-by-element alignment.
3. Click and scroll event mapping and count consistency.
4. Input event order and negative timestamp intervals are preserved.
5. Sorting cannot silently remove negative intervals in the normal adapter path.
6. A malformed movement event cannot create a false transition between surrounding valid movements.
7. Sequence break and segment isolation behavior under non-strict mode.
8. Malformed event handling under both strict and non-strict modes.
9. Empty session handling and integration with extract_phase1_features.
"""

import unittest
import numpy as np
from typing import List, Dict, Any

from ml.features.phase1_live_adapter import (
    Phase1LiveAdapter,
    Phase1LiveAdapterError,
    Phase1MalformedEventError,
    Phase1MissingFieldError,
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

    def test_chronological_sort_option(self):
        out_of_order = [
            {"event_type": "mouse_move", "client_timestamp": 1050, "event_data": {"x": 30, "y": 30}},
            {"event_type": "mouse_move", "client_timestamp": 1000, "event_data": {"x": 10, "y": 10}},
            {"event_type": "mouse_move", "client_timestamp": 1025, "event_data": {"x": 20, "y": 20}},
        ]
        telemetry = adapt_live_events_to_phase1_telemetry(out_of_order, session_id="sort_test", sort_chronologically=True)
        self.assertEqual(telemetry.timestamps, [1000, 1025, 1050])
        self.assertEqual(telemetry.coords, [(10, 10), (20, 20), (30, 30)])
        self.assertEqual(telemetry.diagnostics["negative_dt_count"], 0)
        self.assertTrue(telemetry.diagnostics["sorting_applied"])

    def test_malformed_event_does_not_bridge_surrounding_movements(self):
        """
        Verify that when strict=False, a malformed mouse_move does NOT create
        a false transition bridging the surrounding valid movements.
        """
        events = [
            # Region A: 3 valid moves near (10, 10)
            {"event_type": "mouse_move", "client_timestamp": 1000, "event_data": {"x": 10, "y": 10}},
            {"event_type": "mouse_move", "client_timestamp": 1016, "event_data": {"x": 15, "y": 15}},
            {"event_type": "mouse_move", "client_timestamp": 1032, "event_data": {"x": 20, "y": 20}},
            # Malformed movement event (missing x coordinate)
            {"event_type": "mouse_move", "client_timestamp": 1048, "event_data": {"x": None, "y": 25}},
            # Region B: 12 valid moves near (500, 500) with 5px steps (hypot(5, 5) = 7.071 px)
        ]
        for i in range(12):
            events.append({
                "event_type": "mouse_move",
                "client_timestamp": 2000 + i * 16,
                "event_data": {"x": 500 + i * 5, "y": 500 + i * 5},
            })

        # Adapt under non-strict mode
        telemetry = adapt_live_events_to_phase1_telemetry(events, session_id="no_bridge_test", strict=False)

        # Diagnostics must capture sequence break and segmentation
        self.assertTrue(telemetry.diagnostics["has_sequence_break"])
        self.assertEqual(telemetry.diagnostics["sequence_break_count"], 1)
        self.assertEqual(telemetry.diagnostics["total_movement_segments"], 2)
        self.assertEqual(telemetry.diagnostics["segment_lengths"], [3, 12])
        self.assertEqual(telemetry.diagnostics["malformed_event_count"], 1)

        # Region B is the longest contiguous segment (12 moves vs 3)
        self.assertEqual(len(telemetry.coords), 12)
        self.assertEqual(telemetry.coords[0], (500, 500))
        self.assertEqual(telemetry.coords[-1], (555, 555))
        self.assertEqual(telemetry.timestamps[0], 2000)
        self.assertEqual(telemetry.timestamps[-1], 2000 + 11 * 16)

        # Crucial check: the false transition (20, 20) -> (500, 500) does NOT exist!
        for c in telemetry.coords:
            self.assertGreaterEqual(c[0], 500)
            self.assertGreaterEqual(c[1], 500)

        # Verify through extractor: all 11 transitions are ~7.07 px, never ~678.8 px
        rec = extract_phase1_features(telemetry, d_jump=79.0)
        self.assertAlmostEqual(rec.features["step_dist_median"], 7.071, places=2)
        self.assertEqual(rec.observation_counts["n_bounded_distances"], 11)
        self.assertEqual(rec.diagnostics["extreme_jump_count"], 0)

    def test_explicit_sequence_break_marker_event(self):
        """
        Verify that explicit sequence-break marker events are recognized and segment movements.
        """
        events = [
            {"event_type": "mouse_move", "client_timestamp": 1000, "event_data": {"x": 10, "y": 10}},
            {"event_type": "mouse_move", "client_timestamp": 1016, "event_data": {"x": 15, "y": 15}},
            {"event_type": "sequence_break", "client_timestamp": 1050, "event_data": {}},
            {"event_type": "mouse_move", "client_timestamp": 2000, "event_data": {"x": 200, "y": 200}},
            {"event_type": "mouse_move", "client_timestamp": 2016, "event_data": {"x": 205, "y": 205}},
            {"event_type": "mouse_move", "client_timestamp": 2032, "event_data": {"x": 210, "y": 210}},
        ]

        telemetry = adapt_live_events_to_phase1_telemetry(events, session_id="explicit_break_test")
        self.assertTrue(telemetry.diagnostics["has_sequence_break"])
        self.assertEqual(telemetry.diagnostics["total_movement_segments"], 2)
        self.assertEqual(telemetry.diagnostics["segment_lengths"], [2, 3])
        # Longest segment selected (Region 2, length 3)
        self.assertEqual(len(telemetry.coords), 3)
        self.assertEqual(telemetry.coords[0], (200, 200))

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

        # Non-strict mode: skips bad events, records them in diagnostics
        telemetry = adapt_live_events_to_phase1_telemetry(bad_events, session_id="err_test", strict=False)
        self.assertEqual(len(telemetry.coords), 1)
        self.assertEqual(telemetry.coords[0], (15, 20))
        self.assertEqual(telemetry.diagnostics["malformed_event_count"], 3)
        self.assertEqual(len(telemetry.diagnostics["malformed_events"]), 3)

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

        # Feeding empty telemetry to extract_phase1_features must return all NaNs
        rec = extract_phase1_features(telemetry, d_jump=79.006329)
        self.assertEqual(rec.session_id, "empty_sess")
        for fname in PHASE1_FEATURE_NAMES:
            self.assertTrue(np.isnan(rec.features[fname]))

    def test_end_to_end_extraction_from_adapted_telemetry(self):
        # Generate 15 simulated live SDK mouse moves at ~33ms intervals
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

        telemetry = Phase1LiveAdapter.adapt(events, session_id="e2e_live_session")
        self.assertEqual(telemetry.n_moves, 15)
        self.assertEqual(telemetry.n_clicks, 1)
        self.assertEqual(telemetry.n_scrolls, 1)

        # Extract Phase 1 features
        rec = extract_phase1_features(telemetry, d_jump=79.006329)
        self.assertEqual(rec.session_id, "e2e_live_session")

        # Clicks per 1000 moves: 1 / 15 * 1000 = 66.6667
        self.assertAlmostEqual(rec.features["clicks_per_1000_moves"], 1000.0 / 15.0, places=3)
        # Scrolls per 1000 moves: 1 / 15 * 1000 = 66.6667
        self.assertAlmostEqual(rec.features["scrolls_per_1000_moves"], 1000.0 / 15.0, places=3)
        # Bounded step distance median should be a valid positive number
        self.assertFalse(np.isnan(rec.features["step_dist_median"]))
        self.assertGreater(rec.features["step_dist_median"], 0.0)


if __name__ == "__main__":
    unittest.main()
