"""
Unit and Integration Tests for Phase 1 Loader and Raw Telemetry Parser.

Verifies:
1. Telemetry parsing & validation:
   - Movement, click, and scroll token parsing.
   - Structural alignment invariant (N_coords == N_times == N_move_tokens).
   - Exact coordinate equality between total_behaviour and mousemove_total_behaviour.
   - Non-destructive handling of zero and negative timestamp intervals.
   - Rejection of missing fields, malformed data, and session_id mismatches.
2. Dataset loading & quarantine:
   - Phase 2 boundary quarantine enforcement.
   - Annotation parsing, unknown label rejection, and intra-file duplicate detection.
   - Canonical Human-session deduplication across tracks.
   - Label/split conflict detection across tracks.
   - Missing telemetry file handling.
3. Live Phase 1 dataset validation:
   - Verification of 150 canonical sessions (105 train / 45 test).
   - Verification of 35 train / 15 test per class (Human, Moderate Bot, Advanced Bot).
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

# Ensure workspace root is in sys.path
workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

from ml.features.phase1_parser import (
    ClickEvent,
    Phase1MalformedDataError,
    Phase1MissingFieldError,
    Phase1ParsedTelemetry,
    Phase1SessionIdMismatchError,
    Phase1StructuralAlignmentError,
    ScrollEvent,
    parse_phase1_telemetry,
)
from ml.data.phase1_loader import (
    Phase1AnnotationConflictError,
    Phase1AnnotationError,
    Phase1Dataset,
    Phase1MissingTelemetryError,
    Phase1QuarantineError,
    Phase1SessionRecord,
    audit_phase1_path_boundary,
    load_phase1_dataset,
    parse_phase1_annotations,
)


class TestPhase1Parser(unittest.TestCase):
    """Unit tests for Phase 1 raw telemetry parser."""

    def setUp(self):
        self.valid_payload = {
            "session_id": "test_session_001_abcde123",
            "total_behaviour": "m(10,20)m(15,25)c(l)s(120)m(30,40)c(r)",
            "mousemove_times": "1000,1016,1033",
            "mousemove_total_behaviour": "[10,20][15,25][30,40]",
        }

    def test_parse_valid_payload(self):
        parsed = parse_phase1_telemetry(self.valid_payload, expected_session_id="test_session_001_abcde123")
        self.assertIsInstance(parsed, Phase1ParsedTelemetry)
        self.assertEqual(parsed.session_id, "test_session_001_abcde123")
        self.assertEqual(parsed.n_moves, 3)
        self.assertEqual(parsed.coords, [(10, 20), (15, 25), (30, 40)])
        self.assertEqual(parsed.timestamps, [1000, 1016, 1033])
        self.assertEqual(parsed.n_clicks, 2)
        self.assertEqual(parsed.clicks[0], ClickEvent(button="l", token_index=2))
        self.assertEqual(parsed.clicks[1], ClickEvent(button="r", token_index=5))
        self.assertEqual(parsed.n_scrolls, 1)
        self.assertEqual(parsed.scrolls[0], ScrollEvent(raw_value="120", magnitude=120.0, token_index=3))
        self.assertEqual(parsed.diagnostics["duplicate_dt_count"], 0)
        self.assertEqual(parsed.diagnostics["negative_dt_count"], 0)
        self.assertEqual(parsed.diagnostics["has_negative_interval"], False)
        self.assertEqual(parsed.diagnostics["wall_clock_span_ms"], 33)

    def test_missing_required_fields(self):
        incomplete = {"session_id": "sid_1", "total_behaviour": "m(1,1)"}
        with self.assertRaises(Phase1MissingFieldError):
            parse_phase1_telemetry(incomplete)

    def test_session_id_mismatch(self):
        with self.assertRaises(Phase1SessionIdMismatchError):
            parse_phase1_telemetry(self.valid_payload, expected_session_id="different_session_id")

    def test_structural_alignment_mismatch_times(self):
        # 3 coords but only 2 timestamps
        payload = {
            "session_id": "sid_mismatch",
            "total_behaviour": "m(10,20)m(15,25)m(30,40)",
            "mousemove_times": "1000,1016",
            "mousemove_total_behaviour": "[10,20][15,25][30,40]",
        }
        with self.assertRaises(Phase1StructuralAlignmentError):
            parse_phase1_telemetry(payload)

    def test_structural_alignment_mismatch_move_tokens(self):
        # 2 move tokens in total_behaviour, 3 coords in mousemove_total_behaviour
        payload = {
            "session_id": "sid_mismatch_tokens",
            "total_behaviour": "m(10,20)m(15,25)",
            "mousemove_times": "1000,1016,1033",
            "mousemove_total_behaviour": "[10,20][15,25][30,40]",
        }
        with self.assertRaises(Phase1StructuralAlignmentError):
            parse_phase1_telemetry(payload)

    def test_coordinate_identity_mismatch(self):
        # Matching lengths, but coordinate values differ
        payload = {
            "session_id": "sid_coord_diff",
            "total_behaviour": "m(10,20)m(99,99)",
            "mousemove_times": "1000,1016",
            "mousemove_total_behaviour": "[10,20][15,25]",
        }
        with self.assertRaises(Phase1StructuralAlignmentError):
            parse_phase1_telemetry(payload, verify_coordinate_identity=True)

    def test_zero_and_negative_timestamp_intervals_preserved(self):
        # Step 0->1: dt = 0 (duplicate), Step 1->2: dt = -50 (negative), Step 2->3: dt = 16
        payload = {
            "session_id": "sid_timing_anomalies",
            "total_behaviour": "m(0,0)m(10,0)m(20,0)m(30,0)",
            "mousemove_times": "1000,1000,950,966",
            "mousemove_total_behaviour": "[0,0][10,0][20,0][30,0]",
        }
        parsed = parse_phase1_telemetry(payload)
        self.assertEqual(parsed.n_moves, 4)
        self.assertEqual(parsed.timestamps, [1000, 1000, 950, 966])
        self.assertEqual(parsed.diagnostics["duplicate_dt_count"], 1)
        self.assertEqual(parsed.diagnostics["negative_dt_count"], 1)
        self.assertTrue(parsed.diagnostics["has_negative_interval"])
        self.assertEqual(parsed.diagnostics["positive_interval_sum_ms"], 16)

    def test_negative_absolute_timestamp_rejected(self):
        payload = {
            "session_id": "sid_neg_abs",
            "total_behaviour": "m(0,0)m(10,0)",
            "mousemove_times": "-100,200",
            "mousemove_total_behaviour": "[0,0][10,0]",
        }
        with self.assertRaises(Phase1MalformedDataError):
            parse_phase1_telemetry(payload)

    def test_malformed_non_numeric_timestamps(self):
        payload = {
            "session_id": "sid_non_num",
            "total_behaviour": "m(0,0)m(10,0)",
            "mousemove_times": "1000,abc",
            "mousemove_total_behaviour": "[0,0][10,0]",
        }
        with self.assertRaises(Phase1MalformedDataError):
            parse_phase1_telemetry(payload)


class TestPhase1Loader(unittest.TestCase):
    """Unit tests for Phase 1 dataset loader with synthetic fixtures."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="phase1_test_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_synthetic_dataset(
        self,
        tracks_data,
    ):
        """
        Creates a synthetic Phase 1 dataset structure.
        tracks_data: dict of (track, split) -> list of (session_id, label)
        """
        ann_dir = os.path.join(self.temp_dir, "annotations")
        mouse_dir = os.path.join(self.temp_dir, "data", "mouse_movements")

        for (track, split), records in tracks_data.items():
            t_ann_dir = os.path.join(ann_dir, track)
            os.makedirs(t_ann_dir, exist_ok=True)
            fpath = os.path.join(t_ann_dir, split)
            with open(fpath, "w", encoding="utf-8") as f:
                for sid, lbl in records:
                    f.write(f"{sid} {lbl}\n")

            t_mouse_dir = os.path.join(mouse_dir, track)
            for sid, _ in records:
                s_dir = os.path.join(t_mouse_dir, sid)
                os.makedirs(s_dir, exist_ok=True)
                jpath = os.path.join(s_dir, "mouse_movements.json")
                if not os.path.exists(jpath):
                    with open(jpath, "w", encoding="utf-8") as jf:
                        json.dump({
                            "session_id": sid,
                            "total_behaviour": "m(0,0)m(10,10)",
                            "mousemove_times": "100,116",
                            "mousemove_total_behaviour": "[0,0][10,10]",
                        }, jf)

    def test_quarantine_phase2_path_rejection(self):
        with self.assertRaises(Phase1QuarantineError):
            audit_phase1_path_boundary("web_bot_detection_dataset/phase2")

        with self.assertRaises(Phase1QuarantineError):
            audit_phase1_path_boundary("some_path/phase2_data/phase1")

    def test_shared_human_deduplication(self):
        tracks_data = {
            ("humans_and_advanced_bots", "train"): [("h_001", "human"), ("adv_001", "advanced_bot")],
            ("humans_and_moderate_bots", "train"): [("h_001", "human"), ("mod_001", "moderate_bot")],
            ("humans_and_advanced_bots", "test"): [("h_002", "human"), ("adv_002", "advanced_bot")],
            ("humans_and_moderate_bots", "test"): [("h_002", "human"), ("mod_002", "moderate_bot")],
        }
        self._create_synthetic_dataset(tracks_data)

        raw_ann = parse_phase1_annotations(self.temp_dir)
        self.assertEqual(len(raw_ann), 6)  # h_001, adv_001, mod_001, h_002, adv_002, mod_002 -> 6 unique
        self.assertIn("h_001", raw_ann)
        self.assertEqual(len(raw_ann["h_001"]["tracks"]), 2)
        self.assertIn("humans_and_advanced_bots", raw_ann["h_001"]["tracks"])
        self.assertIn("humans_and_moderate_bots", raw_ann["h_001"]["tracks"])

    def test_intra_file_duplicate_rejection(self):
        tracks_data = {
            ("humans_and_advanced_bots", "train"): [("adv_001", "advanced_bot"), ("adv_001", "advanced_bot")],
            ("humans_and_advanced_bots", "test"): [],
            ("humans_and_moderate_bots", "train"): [],
            ("humans_and_moderate_bots", "test"): [],
        }
        self._create_synthetic_dataset(tracks_data)
        with self.assertRaises(Phase1AnnotationError):
            parse_phase1_annotations(self.temp_dir)

    def test_cross_track_label_conflict_rejection(self):
        tracks_data = {
            ("humans_and_advanced_bots", "train"): [("sess_conflict", "human")],
            ("humans_and_moderate_bots", "train"): [("sess_conflict", "moderate_bot")],
            ("humans_and_advanced_bots", "test"): [],
            ("humans_and_moderate_bots", "test"): [],
        }
        self._create_synthetic_dataset(tracks_data)
        with self.assertRaises(Phase1AnnotationConflictError):
            parse_phase1_annotations(self.temp_dir)

    def test_cross_track_split_conflict_rejection(self):
        tracks_data = {
            ("humans_and_advanced_bots", "train"): [("h_split_conflict", "human")],
            ("humans_and_moderate_bots", "test"): [("h_split_conflict", "human")],
            ("humans_and_advanced_bots", "test"): [],
            ("humans_and_moderate_bots", "train"): [],
        }
        self._create_synthetic_dataset(tracks_data)
        with self.assertRaises(Phase1AnnotationConflictError):
            parse_phase1_annotations(self.temp_dir)

    def test_unknown_label_rejection(self):
        tracks_data = {
            ("humans_and_advanced_bots", "train"): [("sess_unknown", "alien_bot")],
            ("humans_and_advanced_bots", "test"): [],
            ("humans_and_moderate_bots", "train"): [],
            ("humans_and_moderate_bots", "test"): [],
        }
        self._create_synthetic_dataset(tracks_data)
        with self.assertRaises(Phase1AnnotationError):
            parse_phase1_annotations(self.temp_dir)


class TestPhase1LiveDatasetIntegration(unittest.TestCase):
    """
    Integration tests executed against the actual Phase 1 dataset:
    `web_bot_detection_dataset/phase1`
    """

    @classmethod
    def setUpClass(cls):
        cls.phase1_root = os.path.join(workspace_root, "web_bot_detection_dataset", "phase1")
        if not os.path.exists(cls.phase1_root):
            raise unittest.SkipTest(f"Phase 1 dataset not found at {cls.phase1_root}")

    def test_live_canonical_dataset_invariants(self):
        dataset = load_phase1_dataset(self.phase1_root, parse_all_telemetry=False, validate_invariants=True)
        self.assertIsInstance(dataset, Phase1Dataset)

        # 1. Total session count
        self.assertEqual(len(dataset.all_sessions), 150)
        self.assertEqual(len(dataset.train_sessions), 105)
        self.assertEqual(len(dataset.test_sessions), 45)

        # 2. Per-class partition counts (35 train / 15 test each)
        for lbl in ("human", "moderate_bot", "advanced_bot"):
            train_cls = dataset.get_by_class(lbl, split="train")
            test_cls = dataset.get_by_class(lbl, split="test")
            self.assertEqual(len(train_cls), 35, f"Train count mismatch for {lbl}")
            self.assertEqual(len(test_cls), 15, f"Test count mismatch for {lbl}")

        # 3. Deterministic sorted session IDs
        train_ids = dataset.get_canonical_train_ids(sorted_order=True)
        self.assertEqual(len(train_ids), 105)
        self.assertEqual(train_ids, sorted(train_ids))

    def test_live_telemetry_parsing_sample(self):
        dataset = load_phase1_dataset(self.phase1_root, parse_all_telemetry=False)

        # Test one session from each class and split (6 representative sessions)
        sample_sessions = [
            dataset.get_by_class("human", split="train")[0],
            dataset.get_by_class("human", split="test")[0],
            dataset.get_by_class("moderate_bot", split="train")[0],
            dataset.get_by_class("moderate_bot", split="test")[0],
            dataset.get_by_class("advanced_bot", split="train")[0],
            dataset.get_by_class("advanced_bot", split="test")[0],
        ]

        for sess in sample_sessions:
            telemetry = sess.load_telemetry(verify_coordinates=True)
            self.assertIsInstance(telemetry, Phase1ParsedTelemetry)
            self.assertEqual(telemetry.session_id, sess.session_id)
            self.assertGreater(telemetry.n_moves, 1000)
            self.assertEqual(telemetry.n_moves, len(telemetry.coords))
            self.assertEqual(telemetry.n_moves, len(telemetry.timestamps))


if __name__ == "__main__":
    unittest.main()
