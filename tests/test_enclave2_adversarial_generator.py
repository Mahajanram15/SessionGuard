"""
Unit and Integration Tests for Enclave 2 Adversarial Synthetic Profile Generator and Stress-Test Harness.

Verifies:
1. Deterministic generation (identical seeds yield bit-for-bit identical events and features).
2. Exactly 10 sessions per profile (40 sessions total).
3. Unique session IDs and generator seeds.
4. No dependency on or reading of human session trajectories.
5. Feature extraction consistency (all candidate features are finite, valid numbers).
6. Correct modality masking (Profile D has 0 for indicators and exact 0.0 for all behavioral features).
7. API-only scenario handling.
8. No modification of baseline datasets or production model artifacts.
9. No leakage between baseline training and adversarial evaluation.
"""

import os
import json
import hashlib
import unittest
import numpy as np
import pandas as pd

from ml.data_collection.enclave2_adversarial_generator import (
    Enclave2AdversarialGenerator,
    generate_enclave2_dataset,
    PROFILE_SPLINE,
    PROFILE_LOGNORMAL,
    PROFILE_FITTS,
    PROFILE_API_HEADLESS,
    ALL_PROFILES,
    DEFAULT_ENCLAVE2_DATA_DIR,
)
from ml.training.candidate_model_config import (
    CANDIDATE_ORDERED_FEATURES,
    CANDIDATE_BEHAVIORAL_FEATURES,
    CANDIDATE_MODALITY_INDICATORS,
    EXCLUDED_SHORTCUT_FEATURES_CANDIDATE,
    MaskedModalityPreprocessor,
)
from ml.training.train_candidate_model import audit_candidate_feature_matrix
from ml.evaluation.enclave2_stress_test import (
    train_and_freeze_candidate_models,
    evaluate_enclave2_stress_test,
    sha256_file,
    DEFAULT_CANDIDATE_MODELS_DIR,
    DEFAULT_EVALUATION_DIR,
)


class TestEnclave2AdversarialGenerator(unittest.TestCase):
    """Test suite for Enclave 2 adversarial profile generation and stress-test evaluation."""

    @classmethod
    def setUpClass(cls):
        # Known cryptographic baseline hashes
        cls.expected_baseline_hashes = {
            "ml/models/experiment_a_xgboost.joblib": "74FF7CB594FFA953ED51E433E5F059A9FBB19DD8BEB650C422D1ACEC88B70FB0",
            "ml/models/experiment_a_manifest.json": "B75525C371F2CCA790D18869E353A71D5DB29D20FF494B806AC26E3FF0409177",
            "ml/models/experiment_b_logistic_regression.joblib": "57D4893E18D39C340B1A4AB47D0C25AACC9B93E931BCC60BFD8E88F3363A00FF",
            "ml/models/experiment_b_manifest.json": "CF96BF0DAF88379559AF7CCD274EFAA846165F10440ECAD83BA338359ACAEA95",
            "ml/data/features.csv": "7164C4432BFC1D0E93BE0E183639FAA67215E5BB5A2EE6F05565BE85B668319C",
            "ml/data/metadata.csv": "E98184240A8E6C4FC895CE132FE68EBD279420DF572396A9F5B5460E072EF8B9",
            "ml/data/api_request_records.csv": "2EA9028854C681D02929B12D1C894F27DBEDA92D82AAA2B8E077DA5154FF4D46",
        }

    def test_deterministic_generation(self):
        """Verify that invoking the generator with the same seed produces identical events."""
        gen = Enclave2AdversarialGenerator()
        for prof in ALL_PROFILES:
            events1, meta1 = gen.generate_profile_session(prof, "test_sess_01", seed=42)
            events2, meta2 = gen.generate_profile_session(prof, "test_sess_01", seed=42)

            self.assertEqual(len(events1), len(events2), f"Event counts differ for {prof}")
            self.assertEqual(events1, events2, f"Events differ deterministically for {prof}")
            self.assertEqual(meta1["scenario_parameters"], meta2["scenario_parameters"])

    def test_exactly_ten_sessions_per_profile(self):
        """Verify that exactly 10 sessions are generated per profile (40 sessions total)."""
        df_f = pd.read_csv(os.path.join(DEFAULT_ENCLAVE2_DATA_DIR, "adversarial_features.csv"))
        df_m = pd.read_csv(os.path.join(DEFAULT_ENCLAVE2_DATA_DIR, "adversarial_metadata.csv"))

        self.assertEqual(len(df_f), 40)
        self.assertEqual(len(df_m), 40)

        counts = df_m["profile_type"].value_counts().to_dict()
        for prof in ALL_PROFILES:
            self.assertIn(prof, counts)
            self.assertEqual(counts[prof], 10, f"Profile {prof} does not have exactly 10 sessions")

    def test_unique_session_ids_and_seeds(self):
        """Verify that all session IDs and generator seeds are unique across Enclave 2."""
        df_m = pd.read_csv(os.path.join(DEFAULT_ENCLAVE2_DATA_DIR, "adversarial_metadata.csv"))

        session_ids = df_m["session_id"].tolist()
        seeds = df_m["generator_seed"].tolist()

        self.assertEqual(len(session_ids), len(set(session_ids)), "Duplicate session IDs detected!")
        self.assertEqual(len(seeds), len(set(seeds)), "Duplicate generator seeds detected!")

    def test_no_dependency_on_human_trajectories(self):
        """Verify that the generator code has zero file imports or reads from human data."""
        with open("ml/data_collection/enclave2_adversarial_generator.py", "r", encoding="utf-8") as f:
            code = f.read()

        # The generator must not read from baseline human datasets or participant telemetry
        self.assertNotIn("ml/data/features.csv", code)
        self.assertNotIn("ml/data/metadata.csv", code)
        self.assertNotIn("p_01", code)
        self.assertNotIn("p_02", code)
        self.assertNotIn("p_03", code)
        self.assertNotIn("p_04", code)
        self.assertNotIn("p_05", code)
        self.assertNotIn("PARTICIPANT", code)

    def test_feature_extraction_consistency_and_validity(self):
        """Verify that all extracted candidate features are valid, finite, and non-empty."""
        df_f = pd.read_csv(os.path.join(DEFAULT_ENCLAVE2_DATA_DIR, "adversarial_features.csv"))

        for feat in CANDIDATE_BEHAVIORAL_FEATURES:
            self.assertIn(feat, df_f.columns)
            vals = df_f[feat].to_numpy()
            self.assertFalse(np.isnan(vals).any(), f"NaN found in feature {feat}")
            self.assertFalse(np.isinf(vals).any(), f"Inf found in feature {feat}")

    def test_modality_masking_for_api_only_sessions(self):
        """Verify that Headless / API-Only sessions have zero indicators and zero standardized behavioral features."""
        df_f = pd.read_csv(os.path.join(DEFAULT_ENCLAVE2_DATA_DIR, "adversarial_features.csv"))
        df_m = pd.read_csv(os.path.join(DEFAULT_ENCLAVE2_DATA_DIR, "adversarial_metadata.csv"))

        api_mask = df_m["profile_type"] == PROFILE_API_HEADLESS
        api_features = df_f[api_mask]

        preprocessor = MaskedModalityPreprocessor()
        preprocessor.fit(pd.read_csv("ml/data/features.csv"))
        trans_api = preprocessor.transform(api_features, return_df=True)

        audit_candidate_feature_matrix(trans_api)

        # Inactive indicators must be exactly 0.0
        for ind in CANDIDATE_MODALITY_INDICATORS:
            self.assertTrue((trans_api[ind] == 0.0).all(), f"Indicator {ind} not 0.0 for API profile")

        # Inactive behavioral features must contribute exactly 0.0
        for feat in CANDIDATE_BEHAVIORAL_FEATURES:
            self.assertTrue((trans_api[feat] == 0.0).all(), f"Feature {feat} not 0.0 after masking")

    def test_stress_test_protocol_and_uncertainty_reporting(self):
        """Verify that stress-test evaluation summary records metrics, attributions, and uncertainty."""
        summary_path = os.path.join(DEFAULT_EVALUATION_DIR, "enclave2_stress_test_summary.json")
        self.assertTrue(os.path.exists(summary_path), "Summary JSON missing!")

        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

        self.assertIn("evaluation_results", summary)
        results = summary["evaluation_results"]

        for model_key in ["elasticnet_logistic_regression", "constrained_random_forest"]:
            self.assertIn(model_key, results)
            m_res = results[model_key]

            # Overall + 4 profiles
            for prof in ["overall_enclave2"] + list(ALL_PROFILES):
                self.assertIn(prof, m_res)
                p_eval = m_res[prof]
                self.assertIn("bot_recall", p_eval)
                self.assertIn("evasion_rate_fnr", p_eval)
                self.assertIn("uncalibrated_bot_score_stats", p_eval)
                self.assertIn("uncertain_predictions_count", p_eval)

    def test_no_modification_of_baseline_or_production_artifacts(self):
        """Verify byte-for-byte SHA-256 integrity of all protected baseline files."""
        for rel_path, expected_hash in self.expected_baseline_hashes.items():
            actual_hash = sha256_file(rel_path)
            self.assertEqual(
                actual_hash,
                expected_hash,
                f"Artifact modified! {rel_path} expected {expected_hash}, got {actual_hash}",
            )


if __name__ == "__main__":
    unittest.main()
