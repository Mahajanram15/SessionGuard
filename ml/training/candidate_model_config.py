"""
CrossTrace Candidate Multi-Feature Model Configuration & Masked Modality Preprocessor.

Defines:
1. The approved 18-feature candidate schema: 15 scale-free behavioral features and 3 modality indicators.
2. The explicit excluded shortcut feature list (counts, durations, unapproved rates).
3. The feature-to-modality mapping and minimum observation requirements.
4. The MaskedModalityPreprocessor for zero-impact missing-modality standardization.

Guarantees:
- Fully isolated from Experiment A and Experiment B production pipelines.
- Inactive modality features contribute exactly 0.0 to standardized feature vectors.
- Distinguishes modality absence from insufficient observation counts.
- Zero conversion of unavailable measurements into synthetic genuine zeros.
"""

from typing import Dict, List, Tuple, Optional, Any, Union, Set
import math
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ml.features.extractor import FEATURE_COLUMNS


# ==============================================================================
# 1. Candidate Feature Schema (18 Features: 15 Behavioral + 3 Modality Indicators)
# ==============================================================================

CANDIDATE_BEHAVIORAL_FEATURES: Tuple[str, ...] = (
    # A. Pointer Kinematics & Curvature (Scale-Free)
    "mouse_path_straightness",
    "mouse_mean_direction_change",
    "mouse_direction_change_rate",
    "mouse_std_velocity",
    "mouse_std_acceleration",
    "mouse_mean_pause_ms",
    # B. Click Dynamics & Intervals
    "mean_click_interval_ms",
    "std_click_interval_ms",
    "button_click_ratio",
    "link_click_ratio",
    "input_click_ratio",
    # C. Scroll Dynamics
    "mean_scroll_velocity",
    "upward_scroll_ratio",
    # D. Keystroke Dynamics
    "mean_dwell_ms",
    "mean_flight_ms",
)

CANDIDATE_MODALITY_INDICATORS: Tuple[str, ...] = (
    "has_mouse_movement",
    "has_keystrokes",
    "has_scroll",
)

CANDIDATE_ORDERED_FEATURES: Tuple[str, ...] = (
    CANDIDATE_BEHAVIORAL_FEATURES + CANDIDATE_MODALITY_INDICATORS
)


# ==============================================================================
# 2. Explicitly Excluded Shortcut Features
# ==============================================================================

EXCLUDED_SHORTCUT_FEATURES_CANDIDATE: Tuple[str, ...] = (
    # A. Raw Event Counts & Integer Tallies (Duration / Volume Shortcuts)
    "mouse_event_count",
    "total_behavior_event_count",
    "click_count",
    "key_event_count",
    "scroll_event_count",
    "navigation_count",
    "unique_route_count",
    "mouse_direction_change_count",
    "mouse_pause_count",
    "scroll_burst_count",
    "scroll_direction_change_count",
    "repeated_route_count",
    "visibility_event_count",
    "hidden_event_count",
    "focus_event_count",
    "blur_event_count",
    # B. Session Timing & Elapsed Durations
    "session_duration_ms",
    "mouse_session_duration_ms",
    "active_behavior_duration_ms",
    "total_time_away_ms",
    "mean_time_away_ms",
    "max_time_away_ms",
    "time_away_ratio",
    "events_per_second",
    "interaction_density",
    # C. Constant or Unapproved Features
    "paste_rate",
    "mouse_pause_rate",  # Excluded: Not defined in canonical FEATURE_COLUMNS
)


# ==============================================================================
# 3. Feature-to-Modality Mapping & Minimum Observation Thresholds
# ==============================================================================

MODALITY_MOUSE = "mouse"
MODALITY_CLICK = "click"
MODALITY_SCROLL = "scroll"
MODALITY_KEYSTROKE = "keystroke"

VALID_MODALITIES: Set[str] = {
    MODALITY_MOUSE,
    MODALITY_CLICK,
    MODALITY_SCROLL,
    MODALITY_KEYSTROKE,
}

FEATURE_TO_MODALITY_MAPPING: Dict[str, str] = {
    "mouse_path_straightness": MODALITY_MOUSE,
    "mouse_mean_direction_change": MODALITY_MOUSE,
    "mouse_direction_change_rate": MODALITY_MOUSE,
    "mouse_std_velocity": MODALITY_MOUSE,
    "mouse_std_acceleration": MODALITY_MOUSE,
    "mouse_mean_pause_ms": MODALITY_MOUSE,
    "mean_click_interval_ms": MODALITY_CLICK,
    "std_click_interval_ms": MODALITY_CLICK,
    "button_click_ratio": MODALITY_CLICK,
    "link_click_ratio": MODALITY_CLICK,
    "input_click_ratio": MODALITY_CLICK,
    "mean_scroll_velocity": MODALITY_SCROLL,
    "upward_scroll_ratio": MODALITY_SCROLL,
    "mean_dwell_ms": MODALITY_KEYSTROKE,
    "mean_flight_ms": MODALITY_KEYSTROKE,
}

# Distinguishes Modality Absence from Insufficient Observation Count.
# Format: feature_name -> (event_count_column, minimum_events_required)
FEATURE_MINIMUM_OBSERVATION_REQUIREMENTS: Dict[str, Tuple[str, int]] = {
    # Mouse Kinematics require >= 5 movement samples to compute trajectories and variance
    "mouse_path_straightness": ("mouse_event_count", 5),
    "mouse_mean_direction_change": ("mouse_event_count", 5),
    "mouse_direction_change_rate": ("mouse_event_count", 5),
    "mouse_std_velocity": ("mouse_event_count", 5),
    "mouse_std_acceleration": ("mouse_event_count", 5),
    "mouse_mean_pause_ms": ("mouse_event_count", 5),
    # Click Target Ratios require >= 1 click
    "button_click_ratio": ("click_count", 1),
    "link_click_ratio": ("click_count", 1),
    "input_click_ratio": ("click_count", 1),
    # Click Intervals require >= 2 clicks to form an interval
    "mean_click_interval_ms": ("click_count", 2),
    "std_click_interval_ms": ("click_count", 2),
    # Scroll features require >= 1 scroll event
    "mean_scroll_velocity": ("scroll_event_count", 1),
    "upward_scroll_ratio": ("scroll_event_count", 1),
    # Keystroke dwell requires >= 1 key event
    "mean_dwell_ms": ("key_event_count", 1),
    # Keystroke flight requires >= 2 key events to compute transition
    "mean_flight_ms": ("key_event_count", 2),
}


def verify_candidate_schema_against_extractor() -> Tuple[bool, List[str]]:
    """
    Validates that every behavioral feature in the candidate schema is present in the canonical
    extractor's FEATURE_COLUMNS. Returns (is_valid, missing_columns).
    """
    missing = [f for f in CANDIDATE_BEHAVIORAL_FEATURES if f not in FEATURE_COLUMNS]
    return (len(missing) == 0, missing)


# ==============================================================================
# 4. MaskedModalityPreprocessor
# ==============================================================================

class MaskedModalityPreprocessor(BaseEstimator, TransformerMixin):
    """
    Standardizes candidate behavioral features while guaranteeing zero-impact masking
    for inactive modalities and insufficient observation counts.

    Principles:
    1. Fitting Phase:
       - Means (mu_i) and standard deviations (sigma_i) are computed strictly across valid,
         observed feature values in the training partition.
       - Missing values, unavailable measurements, and inactive modality samples are excluded
         from mean/std calculation to prevent distribution distortion.
       - Zero-variance features (sigma_i < eps) default to sigma_i = 1.0.

    2. Transform Phase:
       - If a feature is available and observed:
           z_i = (x_i - mu_i) / sigma_i
       - If a feature is unavailable (modality inactive OR observation requirement not met):
           z_i = 0.0 (EXACTLY zero)
       - Modality indicators (has_mouse, has_keystrokes, has_scroll) are calculated and appended.
       - The output is guaranteed to be a 2D float64 matrix with exactly 18 columns in
         CANDIDATE_ORDERED_FEATURES order with zero NaNs.
    """

    def __init__(
        self,
        behavioral_features: Optional[Tuple[str, ...]] = None,
        indicator_features: Optional[Tuple[str, ...]] = None,
        eps: float = 1e-7,
    ):
        self.behavioral_features = behavioral_features or CANDIDATE_BEHAVIORAL_FEATURES
        self.indicator_features = indicator_features or CANDIDATE_MODALITY_INDICATORS
        self.eps = eps

        # Fitted attributes
        self.means_: Dict[str, float] = {}
        self.stds_: Dict[str, float] = {}
        self.is_fitted_: bool = False

    def _extract_count(self, sample: Any, count_col: str) -> Optional[int]:
        """Safely extracts integer count for modality verification."""
        if isinstance(sample, dict):
            val = sample.get(count_col)
            if val is not None and isinstance(val, (int, float, np.number)) and not np.isnan(val):
                return int(val)
            # Check nested observation_counts dict if present
            obs = sample.get("observation_counts")
            if isinstance(obs, dict) and count_col in obs:
                val = obs[count_col]
                if val is not None and isinstance(val, (int, float, np.number)) and not np.isnan(val):
                    return int(val)
        elif isinstance(sample, pd.Series):
            if count_col in sample.index:
                val = sample[count_col]
                if pd.notna(val):
                    return int(val)
        return None

    def _is_feature_available(
        self,
        sample: Any,
        feature_name: str,
        raw_val: Any,
    ) -> bool:
        """
        Determines whether a feature measurement is genuinely available vs missing/insufficient.
        """
        if raw_val is None:
            return False
        if not isinstance(raw_val, (int, float, np.number)):
            return False
        if np.isnan(raw_val) or np.isinf(raw_val):
            return False

        # Check observation count requirement
        req = FEATURE_MINIMUM_OBSERVATION_REQUIREMENTS.get(feature_name)
        if req is not None:
            count_col, min_count = req
            observed_count = self._extract_count(sample, count_col)
            if observed_count is not None:
                if observed_count < min_count:
                    return False

        # In legacy datasets where count columns may be absent from X, check implicit modality presence:
        # If all features of a modality are exactly 0.0, it can reflect legacy missing sentinel.
        # But if raw_val is valid float and count check passed (or count was absent), feature is available.
        return True

    def fit(self, X: Union[pd.DataFrame, List[Dict[str, Any]], np.ndarray], y: Optional[Any] = None) -> "MaskedModalityPreprocessor":
        """
        Fits feature means and standard deviations strictly on valid, observed feature values.
        """
        df = self._to_dataframe(X)

        self.means_ = {}
        self.stds_ = {}

        for feat in self.behavioral_features:
            if feat not in df.columns:
                self.means_[feat] = 0.0
                self.stds_[feat] = 1.0
                continue

            # Filter for valid, observed values adhering to minimum observation requirements
            valid_vals: List[float] = []
            req = FEATURE_MINIMUM_OBSERVATION_REQUIREMENTS.get(feat)

            for idx, val in df[feat].items():
                row = df.loc[idx]
                if self._is_feature_available(row, feat, val):
                    # Also guard against legacy sentinel 0.0 in modalities with 0 events
                    if req is not None:
                        count_col, min_count = req
                        cnt = self._extract_count(row, count_col)
                        if cnt is not None and cnt < min_count:
                            continue
                    valid_vals.append(float(val))

            if len(valid_vals) > 0:
                mu = float(np.mean(valid_vals))
                sigma = float(np.std(valid_vals, ddof=0))
                self.means_[feat] = mu
                self.stds_[feat] = sigma if sigma > self.eps else 1.0
            else:
                self.means_[feat] = 0.0
                self.stds_[feat] = 1.0

        self.is_fitted_ = True
        return self

    def transform(
        self,
        X: Union[pd.DataFrame, List[Dict[str, Any]], np.ndarray],
        return_df: bool = False,
    ) -> Union[np.ndarray, pd.DataFrame]:
        """
        Transforms input features:
        - Observed features are standardized via (x - mu) / sigma.
        - Inactive modality features and insufficient observation metrics are set to exactly 0.0.
        - Appends modality presence indicators.
        """
        if not self.is_fitted_:
            raise RuntimeError("MaskedModalityPreprocessor must be fitted before calling transform().")

        df = self._to_dataframe(X)
        n_rows = len(df)
        out_matrix = np.zeros((n_rows, len(CANDIDATE_ORDERED_FEATURES)), dtype=np.float64)

        for i in range(n_rows):
            row = df.iloc[i]

            # 1. Evaluate modality indicators
            mouse_cnt = self._extract_count(row, "mouse_event_count")
            key_cnt = self._extract_count(row, "key_event_count")
            scroll_cnt = self._extract_count(row, "scroll_event_count")

            has_mouse = 1.0 if (mouse_cnt is not None and mouse_cnt >= 5) else (
                1.0 if (mouse_cnt is None and pd.notna(row.get("mouse_path_straightness")) and float(row.get("mouse_path_straightness", 0.0)) > 0) else 0.0
            )
            has_keys = 1.0 if (key_cnt is not None and key_cnt >= 1) else (
                1.0 if (key_cnt is None and (float(row.get("mean_dwell_ms", 0.0)) > 0 or float(row.get("typing_speed", 0.0)) > 0)) else 0.0
            )
            has_scroll = 1.0 if (scroll_cnt is not None and scroll_cnt >= 1) else (
                1.0 if (scroll_cnt is None and float(row.get("mean_scroll_velocity", 0.0)) > 0) else 0.0
            )

            # 2. Standardize behavioral features with exact 0.0 masking
            for j, feat in enumerate(self.behavioral_features):
                modality = FEATURE_TO_MODALITY_MAPPING.get(feat)
                is_modality_active = True
                if modality == MODALITY_MOUSE and has_mouse == 0.0:
                    is_modality_active = False
                elif modality == MODALITY_KEYSTROKE and has_keys == 0.0:
                    is_modality_active = False
                elif modality == MODALITY_SCROLL and has_scroll == 0.0:
                    is_modality_active = False
                elif modality == MODALITY_CLICK:
                    click_cnt = self._extract_count(row, "click_count")
                    if click_cnt is not None and click_cnt == 0:
                        is_modality_active = False

                raw_val = row.get(feat) if feat in row else None

                if is_modality_active and self._is_feature_available(row, feat, raw_val):
                    mu = self.means_.get(feat, 0.0)
                    sigma = self.stds_.get(feat, 1.0)
                    z = (float(raw_val) - mu) / sigma
                    # Guard against NaN/inf
                    out_matrix[i, j] = z if (not np.isnan(z) and not np.isinf(z)) else 0.0
                else:
                    # Inactive modality or insufficient observations: EXACTLY 0.0
                    out_matrix[i, j] = 0.0

            # 3. Append indicators
            out_matrix[i, 15] = has_mouse
            out_matrix[i, 16] = has_keys
            out_matrix[i, 17] = has_scroll

        if return_df:
            return pd.DataFrame(out_matrix, columns=list(CANDIDATE_ORDERED_FEATURES))
        return out_matrix

    def _to_dataframe(self, X: Any) -> pd.DataFrame:
        """Normalizes diverse input formats into a clean pandas DataFrame."""
        if isinstance(X, pd.DataFrame):
            return X.copy()
        if isinstance(X, list):
            return pd.DataFrame(X)
        if isinstance(X, dict):
            return pd.DataFrame([X])
        if isinstance(X, np.ndarray):
            if X.shape[1] == len(self.behavioral_features):
                return pd.DataFrame(X, columns=list(self.behavioral_features))
            raise ValueError(
                f"Array shape mismatch: expected {len(self.behavioral_features)} columns, got {X.shape[1]}"
            )
        raise TypeError(f"Unsupported input type for preprocessor: {type(X)}")
