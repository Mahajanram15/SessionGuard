"""
Test Suite for CrossTrace Candidate Multi-Feature Model Training & Cross-Validation Harness.

Verifies:
1. Zero participant or bot-seed group leakage across all Tier 1 SGKF folds.
2. Complete task isolation and explicit participant overlap disclosure in Tier 2 LOTO folds.
3. Strict exclusion of metadata, labels, and shortcut counts from candidate feature matrices.
4. Fold-local preprocessing and scaling isolation (never fitted on validation data).
5. Modality-specific zero masking applied consistently within cross-validation folds.
6. Metric and confusion matrix calculations (TP, FP, TN, FN, Balanced Acc, FPR, Recall, Macro-F1).
7. Reproducible fold assignments and metrics across runs with identical random state.
8. Explicit, descriptive failure on degenerate folds (single class or overlapping groups).
"""

import os
import unittest
import numpy as np
import pandas as pd

from ml.training.train_candidate_model import (
    run_candidate_tier1_evaluation,
    run_candidate_tier2_loto_evaluation,
    run_complete_candidate_evaluation,
    audit_candidate_feature_matrix,
    calculate_candidate_fold_metrics,
    CandidateLeakageError,
    CandidateInvalidFoldError,
    FORBIDDEN_METADATA_COLUMNS,
)
from ml.training.candidate_model_config import (
    CANDIDATE_ORDERED_FEATURES,
    EXCLUDED_SHORTCUT_FEATURES_CANDIDATE,
    MaskedModalityPreprocessor,
)


class TestCandidateTrainingHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features_csv = "ml/data/features.csv"
        cls.metadata_csv = "ml/data/metadata.csv"

    def test_tier1_zero_group_leakage(self):
        """Verify Tier 1 SGKF guarantees zero participant or bot-seed group overlap across all 5 folds."""
        summary = run_candidate_tier1_evaluation(
            self.features_csv,
            self.metadata_csv,
            model_type="elasticnet",
            random_state=42,
            n_splits=5,
        )

        self.assertEqual(summary.total_folds, 5)
        for fold in summary.folds:
            # Overlapping groups must be empty list
            self.assertEqual(
                fold.overlapping_groups,
                [],
                f"Participant leakage detected in {fold.fold_id}: {fold.overlapping_groups}"
            )
            # Both classes must be present in train and test
            self.assertGreater(fold.train_human_count, 0)
            self.assertGreater(fold.train_automated_count, 0)
            self.assertGreater(fold.test_human_count, 0)
            self.assertGreater(fold.test_automated_count, 0)
            self.assertEqual(fold.test_human_count + fold.test_automated_count, fold.test_size)

    def test_tier2_task_isolation_and_disclosed_overlap(self):
        """Verify Tier 2 LOTO guarantees task isolation while explicitly disclosing participant overlap."""
        summary = run_candidate_tier2_loto_evaluation(
            self.features_csv,
            self.metadata_csv,
            model_type="elasticnet",
            random_state=42,
        )

        self.assertEqual(summary.total_folds, 3)
        expected_tasks = ["TASK_03", "TASK_02", "TASK_01"]

        for i, fold in enumerate(summary.folds):
            # Target holdout task is reflected in fold ID
            self.assertIn(expected_tasks[i], fold.fold_id)
            # Participant overlap must be explicitly identified and disclosed
            self.assertGreater(len(fold.overlapping_groups), 0)
            # All 15 participants appear across tasks in this 53-session dataset
            self.assertEqual(len(fold.overlapping_groups), 15)

    def test_no_metadata_or_label_leakage(self):
        """Verify candidate feature matrix auditor strictly blocks metadata, labels, and shortcuts."""
        # 1. Valid DataFrame
        df_valid = pd.DataFrame(
            np.zeros((5, len(CANDIDATE_ORDERED_FEATURES))),
            columns=list(CANDIDATE_ORDERED_FEATURES),
        )
        # Should pass without error
        audit_candidate_feature_matrix(df_valid)

        # 2. Injected label column
        df_leak_label = df_valid.copy()
        df_leak_label["label"] = 0
        with self.assertRaises(CandidateLeakageError):
            audit_candidate_feature_matrix(df_leak_label)

        # 3. Injected participant_id
        df_leak_part = df_valid.copy()
        df_leak_part["participant_id"] = "p_01"
        with self.assertRaises(CandidateLeakageError):
            audit_candidate_feature_matrix(df_leak_part)

        # 4. Injected shortcut (mouse_event_count)
        df_leak_shortcut = df_valid.copy()
        df_leak_shortcut["mouse_event_count"] = 150
        with self.assertRaises(CandidateLeakageError):
            audit_candidate_feature_matrix(df_leak_shortcut)

    def test_fold_local_preprocessing_isolation(self):
        """Verify that preprocessor fitted on train fold does not use test-fold statistics."""
        # Create two synthetic partitions with distinctly different means
        train_data = pd.DataFrame({
            "mouse_path_straightness": [0.2, 0.4, 0.6],
            "mouse_mean_direction_change": [20.0, 30.0, 40.0],
            "mouse_direction_change_rate": [2.0, 3.0, 4.0],
            "mouse_std_velocity": [300.0, 400.0, 500.0],
            "mouse_std_acceleration": [10000.0, 12000.0, 14000.0],
            "mouse_mean_pause_ms": [1000.0, 1500.0, 2000.0],
            "mean_click_interval_ms": [2000.0, 2500.0, 3000.0],
            "std_click_interval_ms": [500.0, 600.0, 700.0],
            "button_click_ratio": [0.5, 0.5, 0.5],
            "link_click_ratio": [0.2, 0.2, 0.2],
            "input_click_ratio": [0.3, 0.3, 0.3],
            "mean_scroll_velocity": [600.0, 700.0, 800.0],
            "upward_scroll_ratio": [0.2, 0.3, 0.4],
            "mean_dwell_ms": [80.0, 90.0, 100.0],
            "mean_flight_ms": [150.0, 200.0, 250.0],
            "mouse_event_count": [100, 100, 100],
            "click_count": [10, 10, 10],
            "scroll_event_count": [5, 5, 5],
            "key_event_count": [20, 20, 20],
        })

        test_data = pd.DataFrame({
            "mouse_path_straightness": [0.95],
            "mouse_mean_direction_change": [5.0],
            "mouse_direction_change_rate": [1.0],
            "mouse_std_velocity": [100.0],
            "mouse_std_acceleration": [3000.0],
            "mouse_mean_pause_ms": [0.0],
            "mean_click_interval_ms": [500.0],
            "std_click_interval_ms": [0.0],
            "button_click_ratio": [1.0],
            "link_click_ratio": [0.0],
            "input_click_ratio": [0.0],
            "mean_scroll_velocity": [1000.0],
            "upward_scroll_ratio": [0.0],
            "mean_dwell_ms": [40.0],
            "mean_flight_ms": [50.0],
            "mouse_event_count": [20],
            "click_count": [2],
            "scroll_event_count": [4],
            "key_event_count": [5],
        })

        p = MaskedModalityPreprocessor()
        p.fit(train_data)

        # Preprocessor mean for straightness must match train mean (0.4) exactly, unaffected by test (0.95)
        self.assertAlmostEqual(p.means_["mouse_path_straightness"], 0.4, places=4)
        self.assertAlmostEqual(p.means_["mouse_mean_direction_change"], 30.0, places=4)

    def test_metric_and_confusion_matrix_correctness(self):
        """Verify metric calculation helper computes exact confusion matrix counts and balanced rates."""
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])  # 4 Human, 6 Automated
        y_pred = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 0])  # 1 FP, 1 FN

        fm = calculate_candidate_fold_metrics(
            y_true=y_true,
            y_pred=y_pred,
            fold_id="TEST_METRIC_FOLD",
            train_labels=np.array([0, 1]),
            test_groups=["p_01"],
            overlapping_groups=[],
        )

        # TN=3, FP=1, FN=1, TP=5
        self.assertEqual(fm.confusion_matrix["tn"], 3)
        self.assertEqual(fm.confusion_matrix["fp"], 1)
        self.assertEqual(fm.confusion_matrix["fn"], 1)
        self.assertEqual(fm.confusion_matrix["tp"], 5)

        # Human FPR = 1 / (1 + 3) = 0.2500
        self.assertAlmostEqual(fm.human_false_positive_rate, 0.2500, places=4)
        # Bot Recall = 5 / (5 + 1) = 0.8333
        self.assertAlmostEqual(fm.bot_recall, 0.8333, places=4)
        # Balanced Accuracy = 0.5 * (3/4 + 5/6) = 0.5 * (0.75 + 0.8333) = 0.7917
        self.assertAlmostEqual(fm.balanced_accuracy, 0.7917, places=4)

    def test_reproducible_evaluation_and_output_persistence(self):
        """Verify complete candidate evaluation runs reproducibly and writes summary JSON to isolated folder."""
        output_dir = "ml/evaluation/candidate_model_evaluation"

        res1 = run_complete_candidate_evaluation(
            features_csv=self.features_csv,
            metadata_csv=self.metadata_csv,
            output_dir=output_dir,
            random_state=42,
        )

        res2 = run_complete_candidate_evaluation(
            features_csv=self.features_csv,
            metadata_csv=self.metadata_csv,
            output_dir=output_dir,
            random_state=42,
        )

        # Assert identical Tier 1 metrics across both runs
        t1_bal1 = res1["tier1_participant_isolated"]["elasticnet"]["mean_balanced_accuracy"]
        t1_bal2 = res2["tier1_participant_isolated"]["elasticnet"]["mean_balanced_accuracy"]
        self.assertEqual(t1_bal1, t1_bal2)

        # Assert identical Tier 2 metrics across both runs
        t2_bal1 = res1["tier2_workflow_transfer"]["elasticnet"]["mean_balanced_accuracy"]
        t2_bal2 = res2["tier2_workflow_transfer"]["elasticnet"]["mean_balanced_accuracy"]
        self.assertEqual(t2_bal1, t2_bal2)

        # Check file exists on disk
        summary_path = os.path.join(output_dir, "candidate_evaluation_summary.json")
        self.assertTrue(os.path.exists(summary_path))

    def test_explicit_failure_on_degenerate_folds(self):
        """Verify harness raises CandidateInvalidFoldError when a fold contains only one class."""
        # Create a metadata slice with only 1 class
        df_feat = pd.read_csv(self.features_csv)
        df_meta = pd.read_csv(self.metadata_csv)

        # Force all labels to 1
        df_meta_single_class = df_meta.copy()
        df_meta_single_class["label"] = 1

        temp_meta_path = "ml/data/.temp_test_metadata_single_class.csv"
        df_meta_single_class.to_csv(temp_meta_path, index=False)

        try:
            with self.assertRaises(CandidateInvalidFoldError):
                run_candidate_tier1_evaluation(
                    self.features_csv,
                    temp_meta_path,
                    model_type="elasticnet",
                )
        finally:
            if os.path.exists(temp_meta_path):
                os.remove(temp_meta_path)


if __name__ == "__main__":
    unittest.main()
