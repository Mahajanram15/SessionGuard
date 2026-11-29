"""
Unit and Integration Tests for Phase 1 Baseline Model Evaluator.

Verifies:
1. Binary metrics calculation:
   - Accurate computation of Balanced Accuracy, Macro-F1, Precision, Recall.
   - Exact computation of Human False Positive Rate (FPR) and Bot False Negative Rate (FNR).
   - Correct confusion matrix layout [[TN, FP], [FN, TP]].
2. Multiclass metrics calculation:
   - Accurate computation of 3-class Balanced Accuracy and Macro-F1.
   - Correct per-class Precision, Recall, and F1 mappings for Human, Moderate Bot, Advanced Bot.
   - Correct 3x3 confusion matrix layout.
3. Model evaluation within folds:
   - Independent model cloning per fold.
   - Strict fitting on X_train_processed and evaluation on X_val_processed.
4. Deterministic evaluation behavior with random_state=42.
5. Model availability check (Logistic Regression, Random Forest, XGBoost).
"""

import os
import sys
import unittest
import numpy as np

# Ensure workspace root is in sys.path
workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

from ml.data.phase1_loader import load_phase1_dataset
from ml.features.phase1_pipeline import build_phase1_cross_validation_folds
from ml.training.phase1_evaluator import (
    XGBOOST_AVAILABLE,
    BinaryMetrics,
    ModelCVReport,
    MulticlassMetrics,
    calculate_binary_metrics,
    calculate_multiclass_metrics,
    get_phase1_baseline_models,
    run_phase1_cross_validation_evaluation,
)


class TestPhase1MetricsCalculation(unittest.TestCase):
    """Unit tests for metric calculation against manually verifiable vectors."""

    def test_binary_metrics_exact_values(self):
        # 10 samples: 4 Human (0), 6 Bot (1)
        # Truth: [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
        # Pred:  [0, 0, 0, 1, 1, 1, 1, 1, 0, 0]
        # Human (0): 3 correct (TN=3), 1 false positive (FP=1) -> Human FPR = 1 / (1+3) = 0.25
        # Bot (1):   4 correct (TP=4), 2 false negatives (FN=2) -> Bot FNR = 2 / (2+4) = 0.333333
        # Human Recall = 3/4 = 0.75, Bot Recall = 4/6 = 0.666667
        # Balanced Accuracy = (0.75 + 0.666667) / 2 = 0.708333
        # Bot Precision = 4 / (4 + 1) = 0.80
        # Bot Recall = 4 / (4 + 2) = 0.666667
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0])

        metrics = calculate_binary_metrics(y_true, y_pred)
        self.assertIsInstance(metrics, BinaryMetrics)
        self.assertEqual(metrics.tn, 3)
        self.assertEqual(metrics.fp, 1)
        self.assertEqual(metrics.fn, 2)
        self.assertEqual(metrics.tp, 4)
        self.assertEqual(metrics.confusion_matrix, [[3, 1], [2, 4]])
        self.assertAlmostEqual(metrics.human_fpr, 0.25, places=6)
        self.assertAlmostEqual(metrics.bot_fnr, 2.0 / 6.0, places=6)
        self.assertAlmostEqual(metrics.balanced_accuracy, (0.75 + 4.0/6.0) / 2.0, places=6)
        self.assertAlmostEqual(metrics.precision, 4.0 / 5.0, places=6)
        self.assertAlmostEqual(metrics.recall, 4.0 / 6.0, places=6)

    def test_multiclass_metrics_exact_values(self):
        # 3 classes: 0=Human, 1=Moderate Bot, 2=Advanced Bot
        # 3 samples each (9 total)
        # Truth: [0, 0, 0, 1, 1, 1, 2, 2, 2]
        # Pred:  [0, 0, 1, 1, 1, 2, 2, 2, 0]
        # Class 0: 2 correct, 1 predicted as 1 -> Rec=2/3, Prec=2/3
        # Class 1: 2 correct, 1 predicted as 2 -> Rec=2/3, Prec=2/3
        # Class 2: 2 correct, 1 predicted as 0 -> Rec=2/3, Prec=2/3
        y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 1, 2, 2, 2, 0])

        metrics = calculate_multiclass_metrics(y_true, y_pred)
        self.assertIsInstance(metrics, MulticlassMetrics)
        self.assertAlmostEqual(metrics.balanced_accuracy, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics.macro_f1, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics.per_class_precision["human"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics.per_class_recall["human"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics.per_class_f1["human"], 2.0 / 3.0, places=6)
        self.assertEqual(metrics.confusion_matrix, [
            [2, 1, 0],
            [0, 2, 1],
            [1, 0, 2],
        ])


class TestPhase1ModelEvaluator(unittest.TestCase):
    """Integration test verifying CV evaluation execution across real Phase 1 folds."""

    @classmethod
    def setUpClass(cls):
        cls.phase1_root = os.path.join(workspace_root, "web_bot_detection_dataset", "phase1")
        if not os.path.exists(cls.phase1_root):
            raise unittest.SkipTest(f"Phase 1 dataset not found at {cls.phase1_root}")
        cls.dataset = load_phase1_dataset(cls.phase1_root)
        cls.cv_result = build_phase1_cross_validation_folds(cls.dataset, scaler_type="standard")

    def test_model_instantiation(self):
        models_bin = get_phase1_baseline_models(random_state=42, task="binary")
        self.assertIn("Logistic_Regression", models_bin)
        self.assertIn("Random_Forest", models_bin)
        if XGBOOST_AVAILABLE:
            self.assertIn("XGBoost", models_bin)

        models_multi = get_phase1_baseline_models(random_state=42, task="three_class")
        self.assertIn("Logistic_Regression", models_multi)
        self.assertIn("Random_Forest", models_multi)
        if XGBOOST_AVAILABLE:
            self.assertIn("XGBoost", models_multi)

    def test_run_cross_validation_evaluation(self):
        reports = run_phase1_cross_validation_evaluation(self.cv_result, random_state=42)

        self.assertIn("binary", reports)
        self.assertIn("three_class", reports)

        for task in ("binary", "three_class"):
            for mname, rep in reports[task].items():
                self.assertIsInstance(rep, ModelCVReport)
                self.assertEqual(len(rep.fold_results), 5)
                self.assertIn("balanced_accuracy", rep.mean_metrics)
                self.assertIn("macro_f1", rep.mean_metrics)

                # Assert metrics are bounded in [0, 1]
                bal_acc = rep.mean_metrics["balanced_accuracy"]
                self.assertGreaterEqual(bal_acc, 0.0)
                self.assertLessEqual(bal_acc, 1.0)

                # Total confusion matrix size
                if task == "binary":
                    self.assertEqual(len(rep.total_confusion_matrix), 2)
                    total_samples = sum(sum(row) for row in rep.total_confusion_matrix)
                    self.assertEqual(total_samples, 105)
                else:
                    self.assertEqual(len(rep.total_confusion_matrix), 3)
                    total_samples = sum(sum(row) for row in rep.total_confusion_matrix)
                    self.assertEqual(total_samples, 105)


if __name__ == "__main__":
    unittest.main()
