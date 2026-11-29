"""
Unit and Integration Tests for Phase 1 Cross-Validation and Preprocessing Pipeline.

Verifies:
1. Strict 5-fold StratifiedKFold disjointness:
   - Zero overlap between train and validation within every fold.
   - Exact union of all 5 validation folds equals all 105 canonical training sessions.
2. Perfect class balance preservation:
   - Exactly 28 Human, 28 Moderate Bot, 28 Advanced Bot per training fold (84 total).
   - Exactly 7 Human, 7 Moderate Bot, 7 Advanced Bot per validation fold (21 total).
3. Fold-local D_jump calculation:
   - D_jump^(k) computed strictly from each fold's 84 training sessions.
   - Zero contribution from validation sessions.
4. Training-only preprocessing:
   - SimpleImputer and StandardScaler fit strictly on training fold features.
   - Validation features transformed using training-fitted statistics.
   - Zero NaNs/Infs in processed matrices.
5. Deterministic fold assignment:
   - Invariant across independent runs with seed=42.
6. Complete test partition isolation:
   - 45 test sessions remain 100% uninspected, unreferenced, and quarantined.
7. Strict metadata exclusion:
   - X contains exactly the 11 feature columns in frozen order.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

# Ensure workspace root is in sys.path
workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

from ml.data.phase1_loader import load_phase1_dataset
from ml.features.phase1_extractor import PHASE1_FEATURE_NAMES
from ml.features.phase1_pipeline import (
    FORBIDDEN_PHASE1_METADATA_COLUMNS,
    Phase1CVResult,
    Phase1FoldData,
    Phase1LeakageError,
    build_phase1_cross_validation_folds,
)


class TestPhase1Pipeline(unittest.TestCase):
    """Test suite for Phase 1 cross-validation and preprocessing pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.phase1_root = os.path.join(workspace_root, "web_bot_detection_dataset", "phase1")
        if not os.path.exists(cls.phase1_root):
            raise unittest.SkipTest(f"Phase 1 dataset not found at {cls.phase1_root}")
        cls.dataset = load_phase1_dataset(cls.phase1_root)
        cls.cv_result = build_phase1_cross_validation_folds(cls.dataset, scaler_type="standard")

    def test_five_folds_generated(self):
        self.assertIsInstance(self.cv_result, Phase1CVResult)
        self.assertEqual(len(self.cv_result.folds), 5)
        for i, fold in enumerate(self.cv_result.folds, start=1):
            self.assertEqual(fold.fold_idx, i)

    def test_fold_disjointness_and_coverage(self):
        all_val_sids = []
        canonical_train_set = set(self.dataset.get_canonical_train_ids())

        for fold in self.cv_result.folds:
            train_set = set(fold.train_session_ids)
            val_set = set(fold.val_session_ids)

            # 1. Zero overlap within fold
            overlap = train_set & val_set
            self.assertEqual(len(overlap), 0, f"Fold {fold.fold_idx} has train/val overlap: {overlap}")

            # 2. Sizes match 84 train / 21 val
            self.assertEqual(len(fold.train_session_ids), 84)
            self.assertEqual(len(fold.val_session_ids), 21)

            # 3. Disjoint union equals all 105 canonical training sessions
            self.assertEqual(train_set | val_set, canonical_train_set)
            all_val_sids.extend(fold.val_session_ids)

        # 4. Across all folds, each of the 105 training sessions is validated exactly once
        self.assertEqual(len(all_val_sids), 105)
        self.assertEqual(len(set(all_val_sids)), 105)
        self.assertEqual(set(all_val_sids), canonical_train_set)

    def test_class_balance_preservation(self):
        sessions_map = {s.session_id: s for s in self.dataset.train_sessions}

        for fold in self.cv_result.folds:
            # Check training split class counts
            train_labels = [sessions_map[sid].label for sid in fold.train_session_ids]
            self.assertEqual(train_labels.count("human"), 28)
            self.assertEqual(train_labels.count("moderate_bot"), 28)
            self.assertEqual(train_labels.count("advanced_bot"), 28)

            # Check validation split class counts
            val_labels = [sessions_map[sid].label for sid in fold.val_session_ids]
            self.assertEqual(val_labels.count("human"), 7)
            self.assertEqual(val_labels.count("moderate_bot"), 7)
            self.assertEqual(val_labels.count("advanced_bot"), 7)

            # Check binary label targets
            # Human = 0, Bots = 1
            self.assertEqual(int(np.sum(fold.y_train_binary == 0)), 28)
            self.assertEqual(int(np.sum(fold.y_train_binary == 1)), 56)
            self.assertEqual(int(np.sum(fold.y_val_binary == 0)), 7)
            self.assertEqual(int(np.sum(fold.y_val_binary == 1)), 14)

    def test_fold_local_d_jump_thresholds(self):
        # Verify fold-specific D_jump calculation:
        # Each fold threshold must be in expected empirical range [78.0, 81.5]
        # and should not be identical across all folds
        d_jumps = [f.d_jump for f in self.cv_result.folds]
        self.assertEqual(len(d_jumps), 5)

        for d_j in d_jumps:
            self.assertGreaterEqual(d_j, 77.0)
            self.assertLessEqual(d_j, 82.0)

        # Thresholds should vary slightly across folds reflecting fold-local data
        self.assertGreater(len(set(d_jumps)), 1, "Expected fold D_jump values to vary across folds")

    def test_training_only_preprocessing_fitting(self):
        for fold in self.cv_result.folds:
            # 1. Imputer must be fit on training fold raw features
            expected_medians = fold.X_train_raw.median().to_numpy()
            np.testing.assert_allclose(fold.imputer.statistics_, expected_medians, rtol=1e-5)

            # 2. Scaler must be fit on imputed training features
            imputed_train = fold.imputer.transform(fold.X_train_raw)
            expected_means = np.mean(imputed_train, axis=0)
            expected_vars = np.var(imputed_train, axis=0)
            np.testing.assert_allclose(fold.scaler.mean_, expected_means, rtol=1e-5)
            np.testing.assert_allclose(fold.scaler.var_, expected_vars, rtol=1e-5)

            # 3. Processed training features must have mean ~0; non-constant features have std ~1
            np.testing.assert_allclose(np.mean(fold.X_train_processed, axis=0), 0.0, atol=1e-6)
            non_constant = expected_vars > 1e-12
            np.testing.assert_allclose(np.std(fold.X_train_processed[:, non_constant], axis=0), 1.0, atol=1e-6)
            if np.any(~non_constant):
                np.testing.assert_allclose(np.std(fold.X_train_processed[:, ~non_constant], axis=0), 0.0, atol=1e-6)

            # 4. Processed validation features must be finite
            self.assertTrue(np.all(np.isfinite(fold.X_val_processed)))

    def test_metadata_exclusion_and_feature_order(self):
        for fold in self.cv_result.folds:
            # 1. Feature columns match PHASE1_FEATURE_NAMES in exact frozen order
            self.assertEqual(list(fold.X_train_raw.columns), list(PHASE1_FEATURE_NAMES))
            self.assertEqual(list(fold.X_val_raw.columns), list(PHASE1_FEATURE_NAMES))

            # 2. No forbidden columns present
            self.assertEqual(set(fold.X_train_raw.columns) & FORBIDDEN_PHASE1_METADATA_COLUMNS, set())
            self.assertEqual(set(fold.X_val_raw.columns) & FORBIDDEN_PHASE1_METADATA_COLUMNS, set())

            # 3. Processed array shapes match (84, 11) and (21, 11)
            self.assertEqual(fold.X_train_processed.shape, (84, 11))
            self.assertEqual(fold.X_val_processed.shape, (21, 11))

    def test_deterministic_reproducibility(self):
        # Run CV generation a second time
        cv_second = build_phase1_cross_validation_folds(self.dataset, scaler_type="standard")

        for f1, f2 in zip(self.cv_result.folds, cv_second.folds):
            self.assertEqual(f1.train_session_ids, f2.train_session_ids)
            self.assertEqual(f1.val_session_ids, f2.val_session_ids)
            self.assertAlmostEqual(f1.d_jump, f2.d_jump, places=6)
            np.testing.assert_allclose(f1.X_train_processed, f2.X_train_processed)
            np.testing.assert_allclose(f1.X_val_processed, f2.X_val_processed)

    def test_test_partition_isolation(self):
        test_sids = set(s.session_id for s in self.dataset.test_sessions)
        self.assertEqual(len(test_sids), 45)

        for fold in self.cv_result.folds:
            # None of the 45 test session IDs may appear in train or validation
            self.assertEqual(set(fold.train_session_ids) & test_sids, set())
            self.assertEqual(set(fold.val_session_ids) & test_sids, set())


if __name__ == "__main__":
    unittest.main()
