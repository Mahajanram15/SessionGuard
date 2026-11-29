"""
Tests for Phase 1 Feature-Dependence and Ablation Diagnostics.
"""

import unittest
import numpy as np
import pandas as pd
from typing import List

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from ml.features.phase1_extractor import PHASE1_FEATURE_NAMES
from ml.features.phase1_pipeline import Phase1CVResult, Phase1FoldData
from ml.training.phase1_diagnostics import (
    compute_per_class_feature_distributions,
    audit_class_distribution_overlap,
    compute_fold_feature_importances,
    run_leave_one_feature_out_ablation,
    evaluate_single_feature_separation,
    ClassFeatureDistribution,
    FeatureOverlapReport,
)


class TestPhase1Diagnostics(unittest.TestCase):
    def setUp(self):
        # Create synthetic DataFrame with 15 sessions (5 human, 5 moderate, 5 advanced)
        np.random.seed(42)
        rows = []
        labels = ["human", "moderate_bot", "advanced_bot"] * 5

        for i, lbl in enumerate(labels):
            row = {
                "session_id": f"sess_{i:03d}",
                "label": lbl,
                "binary_label": 0 if lbl == "human" else 1,
            }
            # Set feature values with known characteristics
            for fname in PHASE1_FEATURE_NAMES:
                if fname == "scrolls_per_1000_moves":
                    # Non-overlapping: human [10, 20], moderate [0, 0], advanced [0, 1]
                    if lbl == "human":
                        val = 15.0 + np.random.uniform(-2, 2)
                    elif lbl == "moderate_bot":
                        val = 0.0
                    else:
                        val = 0.2
                elif fname == "iei_median":
                    # Constant across all
                    val = 17.0
                elif fname == "step_dist_median":
                    # Distinct bands: moderate=1.0, human=4.0, advanced=8.0
                    if lbl == "moderate_bot":
                        val = 1.0
                    elif lbl == "human":
                        val = 4.0
                    else:
                        val = 8.0
                elif fname == "speed_median":
                    # Distinct bands: moderate=60.0, human=250.0, advanced=480.0
                    if lbl == "moderate_bot":
                        val = 60.0
                    elif lbl == "human":
                        val = 250.0
                    else:
                        val = 480.0
                elif fname == "step_dist_iqr":
                    # Non-overlapping human vs bots: human=7.0, moderate=0.2, advanced=1.5
                    if lbl == "human":
                        val = 7.0
                    elif lbl == "moderate_bot":
                        val = 0.2
                    else:
                        val = 1.5
                else:
                    val = np.random.uniform(1.0, 10.0)
                row[fname] = val
            rows.append(row)

        self.df_synthetic = pd.DataFrame(rows)

        # Create synthetic CV result for testing importances & ablation
        # 2 folds, 10 train sessions, 5 val sessions per fold
        folds: List[Phase1FoldData] = []
        for f_idx in range(2):
            val_idx = list(range(f_idx * 5, (f_idx + 1) * 5))
            tr_idx = [i for i in range(15) if i not in val_idx]

            X_tr = self.df_synthetic.iloc[tr_idx][list(PHASE1_FEATURE_NAMES)].values
            X_v = self.df_synthetic.iloc[val_idx][list(PHASE1_FEATURE_NAMES)].values

            y_tr_bin = self.df_synthetic.iloc[tr_idx]["binary_label"].values
            y_v_bin = self.df_synthetic.iloc[val_idx]["binary_label"].values

            y_tr_multi = self.df_synthetic.iloc[tr_idx]["label"].map(
                {"human": 0, "moderate_bot": 1, "advanced_bot": 2}
            ).values
            y_v_multi = self.df_synthetic.iloc[val_idx]["label"].map(
                {"human": 0, "moderate_bot": 1, "advanced_bot": 2}
            ).values

            folds.append(Phase1FoldData(
                fold_idx=f_idx + 1,
                train_session_ids=self.df_synthetic.iloc[tr_idx]["session_id"].tolist(),
                val_session_ids=self.df_synthetic.iloc[val_idx]["session_id"].tolist(),
                d_jump=79.0,
                X_train_raw=pd.DataFrame(X_tr, columns=PHASE1_FEATURE_NAMES),
                X_val_raw=pd.DataFrame(X_v, columns=PHASE1_FEATURE_NAMES),
                X_train_processed=X_tr,
                X_val_processed=X_v,
                y_train_binary=y_tr_bin,
                y_val_binary=y_v_bin,
                y_train_multiclass=y_tr_multi,
                y_val_multiclass=y_v_multi,
                imputer=SimpleImputer(strategy="median").fit(X_tr),
                scaler=StandardScaler().fit(X_tr),
                feature_names=PHASE1_FEATURE_NAMES,
            ))

        self.mock_cv_result = Phase1CVResult(
            folds=folds,
            canonical_train_ids=self.df_synthetic["session_id"].tolist(),
            scaler_type="standard",
            imputer_strategy="median",
        )

    def test_compute_per_class_feature_distributions(self):
        dists = compute_per_class_feature_distributions(self.df_synthetic)
        self.assertEqual(len(dists), 11)
        self.assertIn("scrolls_per_1000_moves", dists)
        self.assertIn("human", dists["scrolls_per_1000_moves"])

        h_dist = dists["scrolls_per_1000_moves"]["human"]
        self.assertIsInstance(h_dist, ClassFeatureDistribution)
        self.assertGreater(h_dist.min, 10.0)
        self.assertGreater(h_dist.mean, 10.0)
        self.assertEqual(h_dist.range, h_dist.max - h_dist.min)

    def test_audit_class_distribution_overlap(self):
        overlap = audit_class_distribution_overlap(self.df_synthetic)
        self.assertEqual(len(overlap), 11)

        # iei_median is constant
        self.assertTrue(overlap["iei_median"].is_constant)
        self.assertTrue(overlap["iei_median"].is_near_constant)

        # scrolls_per_1000_moves is non-overlapping between human and bot
        self.assertTrue(overlap["scrolls_per_1000_moves"].human_vs_bot_non_overlapping)

        # step_dist_median has all three non-overlapping
        self.assertTrue(overlap["step_dist_median"].all_three_non_overlapping)

    def test_compute_fold_feature_importances(self):
        summaries = compute_fold_feature_importances(self.mock_cv_result, task="binary")
        self.assertIn("Logistic_Regression", summaries)
        self.assertIn("Random_Forest", summaries)

        lr_summary = summaries["Logistic_Regression"]
        self.assertEqual(len(lr_summary.mean_importances), 11)
        self.assertEqual(len(lr_summary.ranked_features), 11)
        # All std importances should be non-negative
        for fname in PHASE1_FEATURE_NAMES:
            self.assertGreaterEqual(lr_summary.std_importances[fname], 0.0)

    def test_run_leave_one_feature_out_ablation(self):
        ablation = run_leave_one_feature_out_ablation(self.mock_cv_result, task="binary")
        self.assertIn("Logistic_Regression", ablation)
        self.assertIn("Random_Forest", ablation)

        rf_abl = ablation["Random_Forest"]
        self.assertEqual(len(rf_abl.ablation_by_feature), 11)
        for fname, metrics in rf_abl.ablation_by_feature.items():
            self.assertIn("bal_acc", metrics)
            self.assertIn("delta_bal_acc", metrics)
            self.assertIn("macro_f1", metrics)
            self.assertIn("delta_macro_f1", metrics)

    def test_evaluate_single_feature_separation(self):
        diags = evaluate_single_feature_separation(self.df_synthetic)
        self.assertIn("scrolls_threshold_rule", diags)
        self.assertIn("step_dist_iqr_threshold_rule", diags)
        self.assertIn("step_dist_median_three_class_rule", diags)
        self.assertIn("speed_median_three_class_rule", diags)

        # In synthetic setup, scrolls perfectly separates human and bot
        self.assertEqual(diags["scrolls_threshold_rule"]["balanced_accuracy"], 1.0)
        self.assertEqual(diags["scrolls_threshold_rule"]["human_fpr"], 0.0)
        self.assertEqual(diags["scrolls_threshold_rule"]["bot_fnr"], 0.0)


if __name__ == "__main__":
    unittest.main()
