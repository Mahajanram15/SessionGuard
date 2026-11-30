"""
Unit Tests for CrossTrace Candidate Multi-Feature Configuration & Masked Modality Preprocessor.

Verifies:
1. 18-feature schema composition and 100% alignment with canonical FEATURE_COLUMNS.
2. Explicit exclusion of shortcut counts, timing proxies, and unapproved pause rates.
3. Independent modality inactivity (mouse, keyboard, scroll, clicks).
4. Multiple inactive modalities and completely inactive sessions.
5. Modality present but specific feature below minimum observation threshold (e.g., 1 click, 1 keypress).
6. Constant and zero-variance feature handling without NaN/inf generation.
7. Missing values, None, and infinite inputs sanitized to 0.0.
8. Deterministic idempotence and exact feature ordering.
9. Mathematical proof that inactive modality features contribute exactly 0.0 to linear model predictions.
"""

import unittest
import numpy as np
import pandas as pd

from ml.features.extractor import FEATURE_COLUMNS
from ml.training.candidate_model_config import (
    CANDIDATE_BEHAVIORAL_FEATURES,
    CANDIDATE_MODALITY_INDICATORS,
    CANDIDATE_ORDERED_FEATURES,
    EXCLUDED_SHORTCUT_FEATURES_CANDIDATE,
    FEATURE_TO_MODALITY_MAPPING,
    FEATURE_MINIMUM_OBSERVATION_REQUIREMENTS,
    verify_candidate_schema_against_extractor,
    MaskedModalityPreprocessor,
    MODALITY_MOUSE,
    MODALITY_CLICK,
    MODALITY_SCROLL,
    MODALITY_KEYSTROKE,
)


class TestCandidateModelConfig(unittest.TestCase):
    """Validates candidate model feature schemas, mappings, and preprocessor transformations."""

    def test_schema_composition_and_extractor_alignment(self):
        """Verify candidate schema has exactly 18 features (15 behavioral + 3 indicators) all in FEATURE_COLUMNS."""
        self.assertEqual(len(CANDIDATE_BEHAVIORAL_FEATURES), 15)
        self.assertEqual(len(CANDIDATE_MODALITY_INDICATORS), 3)
        self.assertEqual(len(CANDIDATE_ORDERED_FEATURES), 18)

        # Assert no duplicates
        self.assertEqual(len(set(CANDIDATE_ORDERED_FEATURES)), 18)

        # Assert all 15 behavioral features exist in the canonical extractor
        is_valid, missing = verify_candidate_schema_against_extractor()
        self.assertTrue(is_valid, f"Missing features in extractor: {missing}")
        self.assertEqual(len(missing), 0)

        # Verify mouse_pause_rate is excluded and NOT in behavioral schema
        self.assertNotIn("mouse_pause_rate", CANDIDATE_BEHAVIORAL_FEATURES)
        self.assertIn("mouse_pause_rate", EXCLUDED_SHORTCUT_FEATURES_CANDIDATE)

        # Verify raw event count shortcuts are excluded
        for shortcut in [
            "mouse_event_count",
            "click_count",
            "key_event_count",
            "scroll_event_count",
            "session_duration_ms",
            "scroll_direction_change_count",
        ]:
            self.assertIn(shortcut, EXCLUDED_SHORTCUT_FEATURES_CANDIDATE)
            self.assertNotIn(shortcut, CANDIDATE_BEHAVIORAL_FEATURES)

    def test_feature_to_modality_mapping_completeness(self):
        """Verify every behavioral feature maps to a valid modality and observation threshold."""
        valid_modalities = {MODALITY_MOUSE, MODALITY_CLICK, MODALITY_SCROLL, MODALITY_KEYSTROKE}
        for feat in CANDIDATE_BEHAVIORAL_FEATURES:
            self.assertIn(feat, FEATURE_TO_MODALITY_MAPPING)
            modality = FEATURE_TO_MODALITY_MAPPING[feat]
            self.assertIn(modality, valid_modalities)

            # Minimum observation threshold must exist
            self.assertIn(feat, FEATURE_MINIMUM_OBSERVATION_REQUIREMENTS)
            count_col, min_req = FEATURE_MINIMUM_OBSERVATION_REQUIREMENTS[feat]
            self.assertIsInstance(count_col, str)
            self.assertGreaterEqual(min_req, 1)

    def _get_mock_training_data(self) -> pd.DataFrame:
        """Generates representative multi-modal training data with known distributions."""
        np.random.seed(42)
        n = 50
        data = {
            # Counts
            "mouse_event_count": np.random.randint(50, 200, size=n),
            "click_count": np.random.randint(5, 20, size=n),
            "scroll_event_count": np.random.randint(5, 15, size=n),
            "key_event_count": np.random.randint(10, 40, size=n),
            # Mouse
            "mouse_path_straightness": np.random.uniform(0.1, 0.9, size=n),
            "mouse_mean_direction_change": np.random.uniform(10.0, 40.0, size=n),
            "mouse_direction_change_rate": np.random.uniform(1.0, 5.0, size=n),
            "mouse_std_velocity": np.random.uniform(200.0, 800.0, size=n),
            "mouse_std_acceleration": np.random.uniform(5000.0, 20000.0, size=n),
            "mouse_mean_pause_ms": np.random.uniform(500.0, 3000.0, size=n),
            # Clicks
            "mean_click_interval_ms": np.random.uniform(1000.0, 5000.0, size=n),
            "std_click_interval_ms": np.random.uniform(200.0, 1500.0, size=n),
            "button_click_ratio": np.random.uniform(0.2, 0.8, size=n),
            "link_click_ratio": np.random.uniform(0.1, 0.4, size=n),
            "input_click_ratio": np.random.uniform(0.1, 0.5, size=n),
            # Scroll
            "mean_scroll_velocity": np.random.uniform(400.0, 1200.0, size=n),
            "upward_scroll_ratio": np.random.uniform(0.0, 0.6, size=n),
            # Keys
            "mean_dwell_ms": np.random.uniform(60.0, 150.0, size=n),
            "mean_flight_ms": np.random.uniform(100.0, 300.0, size=n),
        }
        return pd.DataFrame(data)

    def test_single_modality_independently_inactive(self):
        """Verify each modality when independently inactive produces exact 0.0 for all its features."""
        train_df = self._get_mock_training_data()
        preprocessor = MaskedModalityPreprocessor()
        preprocessor.fit(train_df)

        base_sample = train_df.iloc[0].to_dict()

        # 1. Inactive Mouse (mouse_event_count = 0)
        mouse_inactive = dict(base_sample)
        mouse_inactive["mouse_event_count"] = 0
        z_mouse = preprocessor.transform(mouse_inactive)[0]

        # Check mouse features (indices 0..5) are exactly 0.0
        for idx in range(6):
            self.assertEqual(z_mouse[idx], 0.0, f"Mouse feature at index {idx} was not masked to 0.0")
        # Check has_mouse indicator at index 15 is 0.0
        self.assertEqual(z_mouse[15], 0.0)
        # Check other modalities remained non-zero where features differ from mean
        self.assertEqual(z_mouse[16], 1.0)  # has_keystrokes
        self.assertEqual(z_mouse[17], 1.0)  # has_scroll

        # 2. Inactive Keystrokes (key_event_count = 0)
        key_inactive = dict(base_sample)
        key_inactive["key_event_count"] = 0
        z_key = preprocessor.transform(key_inactive)[0]

        # mean_dwell_ms (13) and mean_flight_ms (14) must be 0.0
        self.assertEqual(z_key[13], 0.0)
        self.assertEqual(z_key[14], 0.0)
        self.assertEqual(z_key[16], 0.0)  # has_keystrokes

        # 3. Inactive Scroll (scroll_event_count = 0)
        scroll_inactive = dict(base_sample)
        scroll_inactive["scroll_event_count"] = 0
        z_scroll = preprocessor.transform(scroll_inactive)[0]

        # mean_scroll_velocity (11) and upward_scroll_ratio (12) must be 0.0
        self.assertEqual(z_scroll[11], 0.0)
        self.assertEqual(z_scroll[12], 0.0)
        self.assertEqual(z_scroll[17], 0.0)  # has_scroll

        # 4. Inactive Clicks (click_count = 0)
        click_inactive = dict(base_sample)
        click_inactive["click_count"] = 0
        z_click = preprocessor.transform(click_inactive)[0]

        # click features (indices 6..10) must be 0.0
        for idx in range(6, 11):
            self.assertEqual(z_click[idx], 0.0, f"Click feature at index {idx} was not masked to 0.0")

    def test_multiple_and_all_modalities_inactive(self):
        """Verify behavior when multiple or all modalities are inactive (e.g. empty or API-only sessions)."""
        train_df = self._get_mock_training_data()
        preprocessor = MaskedModalityPreprocessor()
        preprocessor.fit(train_df)

        # Only mouse active; clicks, keys, and scroll are inactive
        only_mouse = {
            "mouse_event_count": 25,
            "click_count": 0,
            "scroll_event_count": 0,
            "key_event_count": 0,
            "mouse_path_straightness": 0.5,
            "mouse_mean_direction_change": 25.0,
            "mouse_direction_change_rate": 2.5,
            "mouse_std_velocity": 450.0,
            "mouse_std_acceleration": 12000.0,
            "mouse_mean_pause_ms": 1500.0,
        }
        z_only_mouse = preprocessor.transform(only_mouse)[0]

        # Mouse features must be standardized non-zero
        self.assertNotEqual(z_only_mouse[0], 0.0)
        self.assertEqual(z_only_mouse[15], 1.0)  # has_mouse

        # All other features (clicks 6..10, scroll 11..12, keys 13..14) must be exactly 0.0
        for idx in range(6, 15):
            self.assertEqual(z_only_mouse[idx], 0.0)
        self.assertEqual(z_only_mouse[16], 0.0)  # has_keystrokes
        self.assertEqual(z_only_mouse[17], 0.0)  # has_scroll

        # Completely empty session (0 events across all channels)
        empty_session = {
            "mouse_event_count": 0,
            "click_count": 0,
            "scroll_event_count": 0,
            "key_event_count": 0,
        }
        z_empty = preprocessor.transform(empty_session)[0]

        # Entire vector must be exact 0.0 across all 18 dimensions
        self.assertTrue(np.all(z_empty == 0.0))
        self.assertEqual(len(z_empty), 18)

    def test_modality_present_but_feature_observation_insufficient(self):
        """
        Verify that when a channel has events, but a specific derived metric requires
        a higher observation threshold (e.g. 1 click or 1 keypress), that feature is masked to 0.0.
        """
        train_df = self._get_mock_training_data()
        preprocessor = MaskedModalityPreprocessor()
        preprocessor.fit(train_df)

        base_sample = train_df.iloc[0].to_dict()

        # Scenario A: Exactly 1 Click
        # button_click_ratio, link_click_ratio, input_click_ratio require >= 1 click (VALID)
        # mean_click_interval_ms, std_click_interval_ms require >= 2 clicks (UNAVAILABLE -> 0.0)
        one_click = dict(base_sample)
        one_click["click_count"] = 1
        one_click["button_click_ratio"] = 1.0
        one_click["link_click_ratio"] = 0.0
        one_click["input_click_ratio"] = 0.0
        one_click["mean_click_interval_ms"] = 0.0  # Sentinel from legacy extractor
        one_click["std_click_interval_ms"] = 0.0

        z_click = preprocessor.transform(one_click)[0]

        # Intervals must be masked to exactly 0.0
        self.assertEqual(z_click[6], 0.0, "mean_click_interval_ms was not masked to 0.0 on 1 click")
        self.assertEqual(z_click[7], 0.0, "std_click_interval_ms was not masked to 0.0 on 1 click")
        # Target ratios are observed and standardized
        self.assertNotEqual(z_click[8], 0.0, "button_click_ratio was incorrectly masked")

        # Scenario B: Exactly 1 Keystroke
        # mean_dwell_ms requires >= 1 key (VALID)
        # mean_flight_ms requires >= 2 keys (UNAVAILABLE -> 0.0)
        one_key = dict(base_sample)
        one_key["key_event_count"] = 1
        one_key["mean_dwell_ms"] = 85.0
        one_key["mean_flight_ms"] = 0.0

        z_key = preprocessor.transform(one_key)[0]
        self.assertNotEqual(z_key[13], 0.0, "mean_dwell_ms was incorrectly masked")
        self.assertEqual(z_key[14], 0.0, "mean_flight_ms was not masked to 0.0 on 1 keystroke")
        self.assertEqual(z_key[16], 1.0)  # has_keystrokes is 1.0

        # Scenario C: Mouse with only 3 movements (< 5 minimum requirement)
        insufficient_mouse = dict(base_sample)
        insufficient_mouse["mouse_event_count"] = 3
        z_mouse = preprocessor.transform(insufficient_mouse)[0]

        for idx in range(6):
            self.assertEqual(z_mouse[idx], 0.0, f"Mouse feature {idx} was not masked on N=3 < 5")
        self.assertEqual(z_mouse[15], 0.0)  # has_mouse_movement is 0.0

    def test_constant_and_zero_variance_features(self):
        """Verify preprocessor handles zero-variance/constant features without division-by-zero or NaNs."""
        train_df = self._get_mock_training_data()
        # Force a feature to be constant
        train_df["input_click_ratio"] = 0.50

        preprocessor = MaskedModalityPreprocessor()
        preprocessor.fit(train_df)

        self.assertIn("input_click_ratio", preprocessor.means_)
        self.assertEqual(preprocessor.means_["input_click_ratio"], 0.50)
        # Standard deviation must default to 1.0
        self.assertEqual(preprocessor.stds_["input_click_ratio"], 1.0)

        # Transform constant sample
        sample = train_df.iloc[0].to_dict()
        sample["input_click_ratio"] = 0.50
        z = preprocessor.transform(sample)[0]

        # (0.50 - 0.50) / 1.0 = 0.0
        self.assertEqual(z[10], 0.0)
        self.assertFalse(np.isnan(z).any())
        self.assertFalse(np.isinf(z).any())

    def test_missing_values_and_invalid_inputs(self):
        """Verify that NaNs, None, and infinite inputs are sanitized to 0.0 without throwing exceptions."""
        train_df = self._get_mock_training_data()
        preprocessor = MaskedModalityPreprocessor()
        preprocessor.fit(train_df)

        sample = train_df.iloc[0].to_dict()
        sample["mouse_std_velocity"] = np.nan
        sample["mouse_std_acceleration"] = None
        sample["mean_scroll_velocity"] = float("inf")

        z = preprocessor.transform(sample)[0]

        self.assertEqual(z[3], 0.0)  # mouse_std_velocity
        self.assertEqual(z[4], 0.0)  # mouse_std_acceleration
        self.assertEqual(z[11], 0.0)  # mean_scroll_velocity
        self.assertFalse(np.isnan(z).any())
        self.assertFalse(np.isinf(z).any())

    def test_deterministic_idempotence_and_feature_ordering(self):
        """Verify transforming the same input twice produces byte-identical vectors and correct column order."""
        train_df = self._get_mock_training_data()
        preprocessor = MaskedModalityPreprocessor()
        preprocessor.fit(train_df)

        df_out = preprocessor.transform(train_df, return_df=True)
        self.assertEqual(list(df_out.columns), list(CANDIDATE_ORDERED_FEATURES))

        # Repeated transform gives identical matrix
        mat1 = preprocessor.transform(train_df)
        mat2 = preprocessor.transform(train_df)
        np.testing.assert_array_equal(mat1, mat2)

    def test_mathematical_proof_zero_log_odds_contribution(self):
        """
        Mathematical Proof:
        For any linear model with weights w, if a modality is inactive, its features
        contribute exactly 0.0 to the dot product w · z.
        """
        train_df = self._get_mock_training_data()
        preprocessor = MaskedModalityPreprocessor()
        preprocessor.fit(train_df)

        # Arbitrary non-zero weights for an ElasticNet model
        np.random.seed(99)
        weights = np.random.uniform(-1.5, 1.5, size=18)

        # Sample with inactive keystrokes (key_event_count = 0)
        sample = train_df.iloc[0].to_dict()
        sample["key_event_count"] = 0
        z = preprocessor.transform(sample)[0]

        # Features 13 (mean_dwell_ms) and 14 (mean_flight_ms)
        keystroke_feature_slice = z[13:15]
        keystroke_weight_slice = weights[13:15]

        # Linear dot product contribution
        contribution = np.dot(keystroke_weight_slice, keystroke_feature_slice)

        self.assertEqual(
            contribution,
            0.0,
            f"Inactive keystroke modality contributed non-zero log-odds: {contribution}"
        )


if __name__ == "__main__":
    unittest.main()
