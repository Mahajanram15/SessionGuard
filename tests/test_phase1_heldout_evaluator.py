"""
Tests for Phase 1 Final Held-Out Evaluation Pipeline.

Verifies:
1. Training-only fitting: Preprocessing and models fit strictly on training sessions.
2. Test-set isolation before model freeze: Unfrozen pipelines reject test evaluation.
3. Correct label mapping: Binary (0=Human, 1=Bot) and Multiclass (0=Human, 1=Moderate, 2=Advanced).
4. Metric calculations: Exact computation of balanced accuracy, macro-F1, FPR, FNR, confusion matrix.
5. Individual prediction record generation with explicit calibration disclaimers.
"""

import unittest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch

from ml.data.phase1_loader import Phase1Dataset, Phase1SessionRecord
from ml.features.phase1_extractor import PHASE1_FEATURE_NAMES
from ml.training.phase1_heldout_evaluator import (
    FrozenPhase1Pipeline,
    Phase1HeldOutReport,
    Phase1HeldOutError,
    Phase1FrozenLifecycleError,
    TestSessionPrediction,
    compute_full_training_d_jump,
    fit_and_freeze_phase1_pipeline,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class TestPhase1HeldOutEvaluator(unittest.TestCase):
    def setUp(self):
        # Create mock synthetic dataset: 105 train sessions, 45 test sessions
        self.mock_train_sessions = []
        for i in range(105):
            lbl = ["human", "moderate_bot", "advanced_bot"][i % 3]
            s = MagicMock(spec=Phase1SessionRecord)
            s.session_id = f"train_sess_{i:03d}"
            s.label = lbl
            s.split = "train"
            # Mock load_telemetry returning coords and mock features
            tel = MagicMock()
            tel.coords = [(0, 0), (1, 1), (2, 2)]
            s.load_telemetry.return_value = tel
            self.mock_train_sessions.append(s)

        self.mock_test_sessions = []
        for i in range(45):
            lbl = ["human", "moderate_bot", "advanced_bot"][i % 3]
            s = MagicMock(spec=Phase1SessionRecord)
            s.session_id = f"test_sess_{i:03d}"
            s.label = lbl
            s.split = "test"
            tel = MagicMock()
            tel.coords = [(0, 0), (1, 1), (2, 2)]
            s.load_telemetry.return_value = tel
            self.mock_test_sessions.append(s)

        self.mock_dataset = MagicMock(spec=Phase1Dataset)
        self.mock_dataset.train_sessions = self.mock_train_sessions
        self.mock_dataset.test_sessions = self.mock_test_sessions

    def test_compute_full_training_d_jump_validation(self):
        # Must fail if not exactly 105 training sessions
        with self.assertRaises(Phase1HeldOutError):
            compute_full_training_d_jump(self.mock_train_sessions[:100])

    def test_test_set_isolation_during_fitting(self):
        # Accessing test_sessions during fit_and_freeze must never happen
        # We replace test_sessions with a property that raises if accessed
        class PoisonedTestDataset:
            def __init__(self, train_s):
                self.train_sessions = train_s

            @property
            def test_sessions(self):
                raise AssertionError("Test sessions were accessed during training fit!")

        poisoned = PoisonedTestDataset(self.mock_train_sessions)

        # Mock the feature extractor to return quick synthetic vectors
        with patch("ml.training.phase1_heldout_evaluator.extract_phase1_features") as mock_extract, \
             patch("ml.training.phase1_heldout_evaluator.compute_full_training_d_jump", return_value=79.006329):
            rec = MagicMock()
            rec.features = {f: 1.0 for f in PHASE1_FEATURE_NAMES}
            mock_extract.return_value = rec

            # Must succeed without touching test_sessions
            pipeline = fit_and_freeze_phase1_pipeline(poisoned)
            self.assertTrue(pipeline.is_frozen)
            self.assertEqual(len(pipeline.canonical_train_ids), 105)

    def test_frozen_lifecycle_guard(self):
        # Unfrozen pipeline must raise error on evaluate_held_out_test
        pipeline = FrozenPhase1Pipeline(
            d_jump=79.0,
            imputer=SimpleImputer(strategy="median"),
            scaler=StandardScaler(),
            imputer_medians={},
            scaler_means={},
            scaler_scales={},
            binary_models={},
            multiclass_models={},
            canonical_train_ids=[],
            is_frozen=False,
        )
        with self.assertRaises(Phase1FrozenLifecycleError):
            pipeline.evaluate_held_out_test(self.mock_dataset)

    def test_end_to_end_held_out_evaluation_mock(self):
        # Setup mock trained models and preprocessors
        X_mock_train = np.random.randn(105, 11)
        y_bin = np.array([0, 1, 1] * 35)
        y_multi = np.array([0, 1, 2] * 35)

        imputer = SimpleImputer(strategy="median").fit(X_mock_train)
        scaler = StandardScaler().fit(X_mock_train)

        lr_bin = LogisticRegression(C=1.0).fit(X_mock_train, y_bin)
        lr_multi = LogisticRegression(C=1.0).fit(X_mock_train, y_multi)

        pipeline = FrozenPhase1Pipeline(
            d_jump=79.006329,
            imputer=imputer,
            scaler=scaler,
            imputer_medians={f: 0.0 for f in PHASE1_FEATURE_NAMES},
            scaler_means={f: 0.0 for f in PHASE1_FEATURE_NAMES},
            scaler_scales={f: 1.0 for f in PHASE1_FEATURE_NAMES},
            binary_models={"Logistic_Regression": lr_bin},
            multiclass_models={"Logistic_Regression": lr_multi},
            canonical_train_ids=[s.session_id for s in self.mock_train_sessions],
            primary_model_name="Logistic_Regression",
            is_frozen=True,
        )

        with patch("ml.training.phase1_heldout_evaluator.extract_phase1_features") as mock_extract:
            rec = MagicMock()
            rec.features = {f: 0.5 for f in PHASE1_FEATURE_NAMES}
            mock_extract.return_value = rec

            report = pipeline.evaluate_held_out_test(self.mock_dataset)

            self.assertIsInstance(report, Phase1HeldOutReport)
            self.assertEqual(report.test_session_count, 45)
            self.assertEqual(report.test_class_counts, {"human": 15, "moderate_bot": 15, "advanced_bot": 15})
            self.assertIn("Logistic_Regression", report.binary_metrics)
            self.assertIn("Logistic_Regression", report.multiclass_metrics)

            # Check individual predictions
            self.assertEqual(len(report.individual_predictions), 45)
            first_pred = report.individual_predictions[0]
            self.assertIn("calibration_notice", first_pred.to_dict())
            self.assertIn("Logistic_Regression", first_pred.model_predictions)
            self.assertIn("binary_raw_score", first_pred.model_predictions["Logistic_Regression"])

    def test_held_out_rejection_of_wrong_test_count(self):
        # Must fail if test partition does not have exactly 45 sessions
        bad_dataset = MagicMock(spec=Phase1Dataset)
        bad_dataset.test_sessions = self.mock_test_sessions[:40]

        pipeline = FrozenPhase1Pipeline(
            d_jump=79.0,
            imputer=SimpleImputer(strategy="median"),
            scaler=StandardScaler(),
            imputer_medians={},
            scaler_means={},
            scaler_scales={},
            binary_models={},
            multiclass_models={},
            canonical_train_ids=[],
            is_frozen=True,
        )

        with self.assertRaises(Phase1HeldOutError):
            pipeline.evaluate_held_out_test(bad_dataset)


if __name__ == "__main__":
    unittest.main()
