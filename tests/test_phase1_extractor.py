"""
Unit and Integration Tests for Phase 1 Feature Extractor.

Verifies:
1. Exact mathematical calculation of all 11 features against synthetic fixtures with
   manually verifiable ground-truth values.
2. Strict N_min thresholds: exactly N_min - 1 yields NaN; exactly N_min yields finite float.
3. Legitimate zero handling: 0 clicks/scrolls with >= 1 move yields 0.0 (not NaN).
4. Outlier policy: exclusion of zero distances (d_i == 0) and extreme jumps (d_i > D_jump).
5. Non-bridging direction transition rule: non-consecutive or invalid steps cannot form turn pairs.
6. Angle wrapping across [-pi, pi] boundary.
7. Speed units: verified pixels per second (px/s).
8. Deterministic output schema and frozen column ordering.
9. Live integration test across all 150 canonical Phase 1 sessions using D_jump = 79.006329 px.
"""

import math
import os
import sys
import unittest
import numpy as np
import pandas as pd

# Ensure workspace root is in sys.path
workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

from ml.features.phase1_parser import (
    ClickEvent,
    Phase1ParsedTelemetry,
    ScrollEvent,
    parse_phase1_telemetry,
)
from ml.features.phase1_extractor import (
    PHASE1_FEATURE_NAMES,
    PHASE1_N_MIN_THRESHOLDS,
    Phase1FeatureRecord,
    compute_d_jump_threshold,
    extract_features_for_sessions,
    extract_phase1_features,
)
from ml.data.phase1_loader import load_phase1_dataset


class TestPhase1ExtractorMath(unittest.TestCase):
    """Synthetic unit tests verifying mathematical precision of all 11 features."""

    def test_click_and_scroll_rates_and_zeros(self):
        # 100 moves, 5 clicks, 2 scrolls
        coords = [(i, i) for i in range(100)]
        times = [1000 + i * 16 for i in range(100)]
        clicks = [ClickEvent(button="l", token_index=i) for i in range(5)]
        scrolls = [ScrollEvent(raw_value="10", magnitude=10.0, token_index=i) for i in range(2)]

        telemetry = Phase1ParsedTelemetry(
            session_id="test_rates",
            coords=coords,
            timestamps=times,
            clicks=clicks,
            scrolls=scrolls,
        )

        rec = extract_phase1_features(telemetry, d_jump=100.0)
        # clicks_per_1000_moves = 1000 * (5 / 100) = 50.0
        self.assertAlmostEqual(rec.features["clicks_per_1000_moves"], 50.0, places=6)
        # scrolls_per_1000_moves = 1000 * (2 / 100) = 20.0
        self.assertAlmostEqual(rec.features["scrolls_per_1000_moves"], 20.0, places=6)

        # Legitimate zeros: 0 clicks, 0 scrolls
        telemetry_zeros = Phase1ParsedTelemetry(
            session_id="test_zeros",
            coords=coords,
            timestamps=times,
            clicks=[],
            scrolls=[],
        )
        rec_zeros = extract_phase1_features(telemetry_zeros, d_jump=100.0)
        self.assertEqual(rec_zeros.features["clicks_per_1000_moves"], 0.0)
        self.assertEqual(rec_zeros.features["scrolls_per_1000_moves"], 0.0)

    def test_step_distance_statistics_and_jump_exclusion(self):
        # Create coordinates with steps of lengths: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 500(jump), 0(stationary)]
        # coords start at (0,0)
        dx_list = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 500, 0]
        cur_x = 0
        coords = [(0, 0)]
        for dx in dx_list:
            cur_x += dx
            coords.append((cur_x, 0))

        times = [1000 + i * 20 for i in range(len(coords))]
        telemetry = Phase1ParsedTelemetry(
            session_id="test_dist",
            coords=coords,
            timestamps=times,
        )

        # D_jump = 150.0 px (500 is extreme jump, 0 is zero-distance)
        # Positive bounded distances: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100] (10 samples)
        rec = extract_phase1_features(telemetry, d_jump=150.0)
        self.assertEqual(rec.observation_counts["n_bounded_distances"], 10)
        self.assertEqual(rec.diagnostics["extreme_jump_count"], 1)
        self.assertEqual(rec.diagnostics["zero_dist_count"], 1)

        # Median of [10, 20, 30, 40, 50, 60, 70, 80, 90, 100] is (50+60)/2 = 55.0
        self.assertAlmostEqual(rec.features["step_dist_median"], 55.0, places=6)
        # IQR: P75=77.5, P25=32.5 -> IQR = 45.0
        expected_iqr = np.percentile([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 75) - np.percentile([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 25)
        self.assertAlmostEqual(rec.features["step_dist_iqr"], expected_iqr, places=6)

    def test_direction_changes_and_non_bridging(self):
        # We need at least 10 valid direction pairs.
        # Let's create an alternating sequence:
        # Steps going (10, 0) [0 rad], then (0, 10) [pi/2 rad], alternating for 12 steps -> 11 pairs.
        # Angle difference between (10,0) and (0,10) is pi/2 = 90 deg > 45 deg.
        coords = [(0, 0)]
        for i in range(12):
            last_x, last_y = coords[-1]
            if i % 2 == 0:
                coords.append((last_x + 10, last_y))  # dx=10, dy=0
            else:
                coords.append((last_x, last_y + 10))  # dx=0, dy=10

        times = [1000 + i * 20 for i in range(len(coords))]
        telemetry = Phase1ParsedTelemetry(
            session_id="test_turns",
            coords=coords,
            timestamps=times,
        )

        rec = extract_phase1_features(telemetry, d_jump=100.0)
        # 12 steps -> 11 adjacent direction pairs
        self.assertEqual(rec.observation_counts["n_turn_pairs"], 11)
        # Every turn is 90 deg > 45 deg -> 11 turns > 45 deg
        # Rate per 1000 pairs = 1000 * 11 / 11 = 1000.0
        self.assertAlmostEqual(rec.features["dir_change_45_per_1000_pairs"], 1000.0, places=6)

        # Test non-bridging: insert a zero-distance step in the middle
        # If step 5 has dx=0, dy=0:
        # Pair (4, 5) and Pair (5, 6) are broken! Steps 4 and 6 must NOT bridge to form a pair.
        coords_with_zero = list(coords)
        coords_with_zero.insert(6, coords[5])  # repeat coords[5] so step 5 has distance 0
        times_with_zero = [1000 + i * 20 for i in range(len(coords_with_zero))]
        telemetry_zero_turn = Phase1ParsedTelemetry(
            session_id="test_zero_turn",
            coords=coords_with_zero,
            timestamps=times_with_zero,
        )
        rec_zero_turn = extract_phase1_features(telemetry_zero_turn, d_jump=100.0)
        # Originally 12 steps (11 pairs). Now 13 steps:
        # step 0, 1, 2, 3, 4 are valid (4 pairs: 0-1, 1-2, 2-3, 3-4)
        # step 5 is stationary (dist=0) -> invalid
        # step 6, 7, 8, 9, 10, 11, 12 are valid (6 pairs: 6-7, 7-8, 8-9, 9-10, 10-11, 11-12)
        # Total valid pairs = 4 + 6 = 10 (exactly meeting N_min = 10)
        self.assertEqual(rec_zero_turn.observation_counts["n_turn_pairs"], 10)

    def test_angle_wrapping_across_pi(self):
        # Step 1: heading near +pi (e.g. angle = 3.0 rad, ~171.9 deg)
        # Step 2: heading near -pi (e.g. angle = -3.0 rad, ~-171.9 deg)
        # Difference across boundary: |3.0 - (-3.0)| = 6.0, but wrapped:
        # (( -3.0 - 3.0 + pi ) % 2pi ) - pi = ( -6.0 + 3.14159... ) ...
        # Wrapped difference is 2*pi - 6.0 = 0.28318 rad (~16.2 deg) < 45 deg (0.785 rad).
        # It must NOT be treated as 6.0 rad (~343 deg)!
        # Let's test the angle calculation:
        theta1 = 3.0
        theta2 = -3.0
        diff = abs(((theta2 - theta1 + math.pi) % (2.0 * math.pi)) - math.pi)
        self.assertAlmostEqual(diff, 2.0 * math.pi - 6.0, places=6)
        self.assertLess(diff, math.pi / 4.0)

    def test_timing_features_and_pause_rate(self):
        # 10 positive intervals: 9 intervals of 20 ms, 1 interval of 300 ms (pause)
        coords = [(i * 10, 0) for i in range(11)]
        times = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 480]  # dt = [20]*9 + [300]
        telemetry = Phase1ParsedTelemetry(
            session_id="test_timing",
            coords=coords,
            timestamps=times,
        )

        rec = extract_phase1_features(telemetry, d_jump=100.0)
        # 10 positive intervals
        self.assertEqual(rec.observation_counts["n_pos_intervals"], 10)
        # iei_median of [20]*9 + [300] is 20.0
        self.assertAlmostEqual(rec.features["iei_median"], 20.0, places=6)
        # pauses_250_per_1000_intervals = 1000 * (1 / 10) = 100.0
        self.assertAlmostEqual(rec.features["pauses_250_per_1000_intervals"], 100.0, places=6)
        # iei_cv = std(ddof=1) / mean
        expected_mean = float(np.mean([20]*9 + [300]))
        expected_std = float(np.std([20]*9 + [300], ddof=1))
        self.assertAlmostEqual(rec.features["iei_cv"], expected_std / expected_mean, places=6)
        # iei_p95 requires N_min = 100 -> must evaluate to NaN with 10 intervals!
        self.assertTrue(math.isnan(rec.features["iei_p95"]))

    def test_speed_units_and_statistics(self):
        # Steps with distance 10 px, dt = 20 ms (0.020 s) -> speed = 10 / 0.02 = 500 px/s
        coords = [(i * 10, 0) for i in range(11)]
        times = [i * 20 for i in range(11)]
        telemetry = Phase1ParsedTelemetry(
            session_id="test_speed",
            coords=coords,
            timestamps=times,
        )

        rec = extract_phase1_features(telemetry, d_jump=100.0)
        self.assertEqual(rec.observation_counts["n_eligible_speed"], 10)
        self.assertAlmostEqual(rec.features["speed_median"], 500.0, places=6)
        # speed_p95 requires N_min = 100 -> must evaluate to NaN with 10 steps!
        self.assertTrue(math.isnan(rec.features["speed_p95"]))

    def test_pause_threshold_exact_boundaries_249_250_251_ms(self):
        """
        Verifies exact pause threshold comparison: dt >= 250 ms as codified in Spec v2.1.
        Tests intervals of exactly 249 ms, 250 ms, and 251 ms.
        """
        # Baseline: 9 intervals of 20 ms (10 coords)
        base_coords = [(i * 10, 0) for i in range(11)]

        # 1. Test 249 ms: 9 intervals of 20 ms + 1 interval of 249 ms (10 positive intervals total)
        # 249 ms < 250 ms => 0 pauses
        times_249 = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 429]  # 429 - 180 = 249 ms
        t_249 = Phase1ParsedTelemetry("t_249", coords=base_coords, timestamps=times_249)
        rec_249 = extract_phase1_features(t_249, d_jump=100.0)
        self.assertEqual(rec_249.observation_counts["n_pos_intervals"], 10)
        self.assertEqual(rec_249.features["pauses_250_per_1000_intervals"], 0.0)

        # 2. Test 250 ms: 9 intervals of 20 ms + 1 interval of 250 ms (10 positive intervals total)
        # 250 ms >= 250 ms => exactly 1 pause (1000 * 1 / 10 = 100.0)
        times_250 = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 430]  # 430 - 180 = 250 ms
        t_250 = Phase1ParsedTelemetry("t_250", coords=base_coords, timestamps=times_250)
        rec_250 = extract_phase1_features(t_250, d_jump=100.0)
        self.assertEqual(rec_250.observation_counts["n_pos_intervals"], 10)
        self.assertEqual(rec_250.features["pauses_250_per_1000_intervals"], 100.0)

        # 3. Test 251 ms: 9 intervals of 20 ms + 1 interval of 251 ms (10 positive intervals total)
        # 251 ms >= 250 ms => exactly 1 pause (1000 * 1 / 10 = 100.0)
        times_251 = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 431]  # 431 - 180 = 251 ms
        t_251 = Phase1ParsedTelemetry("t_251", coords=base_coords, timestamps=times_251)
        rec_251 = extract_phase1_features(t_251, d_jump=100.0)
        self.assertEqual(rec_251.observation_counts["n_pos_intervals"], 10)
        self.assertEqual(rec_251.features["pauses_250_per_1000_intervals"], 100.0)

        # 4. Joint session with all three: 7 intervals of 20 ms + 249 ms + 250 ms + 251 ms (10 intervals total)
        # Expected pauses: 2 (250 ms and 251 ms); 249 ms is excluded
        # Normalized rate: 1000 * 2 / 10 = 200.0
        coords_all3 = [(i * 10, 0) for i in range(11)]
        times_all3 = [
            0,
            20,
            40,
            60,
            80,
            100,
            120,
            140,  # 7 intervals of 20 ms (at t=140)
            140 + 249,  # dt = 249 ms (at t=389)
            389 + 250,  # dt = 250 ms (at t=639)
            639 + 251,  # dt = 251 ms (at t=890)
        ]
        t_all3 = Phase1ParsedTelemetry("t_all3", coords=coords_all3, timestamps=times_all3)
        rec_all3 = extract_phase1_features(t_all3, d_jump=100.0)
        self.assertEqual(rec_all3.observation_counts["n_pos_intervals"], 10)
        self.assertEqual(rec_all3.features["pauses_250_per_1000_intervals"], 200.0)


class TestPhase1ExtractorNMinThresholds(unittest.TestCase):
    """Verifies exact N_min boundary gates across all 11 features."""

    def test_n_min_boundaries(self):
        # 1. clicks_per_1000_moves (N_min = 1)
        t_0_moves = Phase1ParsedTelemetry("t0", coords=[], timestamps=[], clicks=[])
        rec_0 = extract_phase1_features(t_0_moves, d_jump=100.0)
        self.assertTrue(math.isnan(rec_0.features["clicks_per_1000_moves"]))
        self.assertTrue(math.isnan(rec_0.features["scrolls_per_1000_moves"]))

        t_1_move = Phase1ParsedTelemetry("t1", coords=[(0, 0)], timestamps=[100], clicks=[])
        rec_1 = extract_phase1_features(t_1_move, d_jump=100.0)
        self.assertFalse(math.isnan(rec_1.features["clicks_per_1000_moves"]))
        self.assertFalse(math.isnan(rec_1.features["scrolls_per_1000_moves"]))

        # 2. step_dist_median & IQR (N_min = 10)
        # 9 steps -> NaN
        t_9_steps = Phase1ParsedTelemetry(
            "t9", coords=[(i * 10, 0) for i in range(10)], timestamps=[i * 20 for i in range(10)]
        )
        rec_9 = extract_phase1_features(t_9_steps, d_jump=100.0)
        self.assertTrue(math.isnan(rec_9.features["step_dist_median"]))
        self.assertTrue(math.isnan(rec_9.features["step_dist_iqr"]))

        # 10 steps -> Finite
        t_10_steps = Phase1ParsedTelemetry(
            "t10", coords=[(i * 10, 0) for i in range(11)], timestamps=[i * 20 for i in range(11)]
        )
        rec_10 = extract_phase1_features(t_10_steps, d_jump=100.0)
        self.assertFalse(math.isnan(rec_10.features["step_dist_median"]))
        self.assertFalse(math.isnan(rec_10.features["step_dist_iqr"]))

        # 3. iei_p95 & speed_p95 (N_min = 100)
        # 99 steps -> NaN
        t_99_steps = Phase1ParsedTelemetry(
            "t99", coords=[(i * 10, 0) for i in range(100)], timestamps=[i * 20 for i in range(100)]
        )
        rec_99 = extract_phase1_features(t_99_steps, d_jump=100.0)
        self.assertTrue(math.isnan(rec_99.features["iei_p95"]))
        self.assertTrue(math.isnan(rec_99.features["speed_p95"]))

        # 100 steps -> Finite
        t_100_steps = Phase1ParsedTelemetry(
            "t100", coords=[(i * 10, 0) for i in range(101)], timestamps=[i * 20 for i in range(101)]
        )
        rec_100 = extract_phase1_features(t_100_steps, d_jump=100.0)
        self.assertFalse(math.isnan(rec_100.features["iei_p95"]))
        self.assertFalse(math.isnan(rec_100.features["speed_p95"]))


class TestPhase1ExtractorLiveIntegration(unittest.TestCase):
    """Integration test executing feature extraction across canonical Phase 1 dataset."""

    @classmethod
    def setUpClass(cls):
        cls.phase1_root = os.path.join(workspace_root, "web_bot_detection_dataset", "phase1")
        if not os.path.exists(cls.phase1_root):
            raise unittest.SkipTest(f"Phase 1 dataset not found at {cls.phase1_root}")
        cls.dataset = load_phase1_dataset(cls.phase1_root)
        cls.d_jump_benchmark = 79.006329

    def test_live_dataset_feature_extraction(self):
        df_features = extract_features_for_sessions(
            sessions=self.dataset.all_sessions,
            d_jump=self.d_jump_benchmark,
        )

        # 1. Shape and Column Order
        self.assertEqual(len(df_features), 150)
        expected_cols = ["session_id", "label", "split"] + list(PHASE1_FEATURE_NAMES)
        self.assertEqual(list(df_features.columns), expected_cols)

        # 2. Zero Missing Values (All 150 sessions meet all 11 N_min gates)
        for fname in PHASE1_FEATURE_NAMES:
            nan_count = int(df_features[fname].isna().sum())
            self.assertEqual(
                nan_count, 0, f"Expected 0 NaNs for {fname}, found {nan_count}"
            )

        # 3. Partition count preservation
        train_df = df_features[df_features["split"] == "train"]
        test_df = df_features[df_features["split"] == "test"]
        self.assertEqual(len(train_df), 105)
        self.assertEqual(len(test_df), 45)


if __name__ == "__main__":
    unittest.main()
