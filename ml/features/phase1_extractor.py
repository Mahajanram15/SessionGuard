"""
CrossTrace Phase 1: Dedicated 11-Feature Behavioral Extractor.

Implements the 11 approved scale-free behavioral features defined in
`docs/phase1-feature-extraction-v2.1.md`:
1. clicks_per_1000_moves (N_min = 1)
2. scrolls_per_1000_moves (N_min = 1)
3. step_dist_median (N_min = 10)
4. step_dist_iqr (N_min = 10)
5. dir_change_45_per_1000_pairs (N_min = 10)
6. iei_median (N_min = 10)
7. iei_p95 (N_min = 100)
8. iei_cv (N_min = 10)
9. pauses_250_per_1000_intervals (N_min = 10)
10. speed_median (N_min = 10)
11. speed_p95 (N_min = 100)

Enforces:
1. Strict N_min thresholds: Below N_min, emits NaN/UNAVAILABLE (never substitutes zero).
2. Legitimate numeric zero: Emits 0.0 when denominator >= N_min and numerator is 0.
3. Explicit D_jump parameter: Supplied from training partition, never computed from test data.
4. Non-bridging direction transition pairs: Adjacency strictly required across eligible steps.
5. Wrapped angular differences in [0, pi].
6. Complete isolation from live browser SDK extractor and historical pipelines.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Any
import math
import numpy as np
import pandas as pd

from ml.features.phase1_parser import Phase1ParsedTelemetry


# Canonical 11 feature names in strict frozen ordering
PHASE1_FEATURE_NAMES: Tuple[str, ...] = (
    "clicks_per_1000_moves",
    "scrolls_per_1000_moves",
    "step_dist_median",
    "step_dist_iqr",
    "dir_change_45_per_1000_pairs",
    "iei_median",
    "iei_p95",
    "iei_cv",
    "pauses_250_per_1000_intervals",
    "speed_median",
    "speed_p95",
)

# Approved N_min thresholds per feature
PHASE1_N_MIN_THRESHOLDS: Dict[str, int] = {
    "clicks_per_1000_moves": 1,
    "scrolls_per_1000_moves": 1,
    "step_dist_median": 10,
    "step_dist_iqr": 10,
    "dir_change_45_per_1000_pairs": 10,
    "iei_median": 10,
    "iei_p95": 100,
    "iei_cv": 10,
    "pauses_250_per_1000_intervals": 10,
    "speed_median": 10,
    "speed_p95": 100,
}


@dataclass
class Phase1FeatureRecord:
    """Container holding extracted features, observation counts, and diagnostics for a session."""
    session_id: str
    features: Dict[str, float]
    observation_counts: Dict[str, int]
    diagnostics: Dict[str, Any]

    def to_dict(self, include_meta: bool = True) -> Dict[str, Any]:
        result = {}
        if include_meta:
            result["session_id"] = self.session_id
        for fname in PHASE1_FEATURE_NAMES:
            result[fname] = self.features.get(fname, float("nan"))
        if include_meta:
            for k, v in self.observation_counts.items():
                result[f"obs_{k}"] = v
            for k, v in self.diagnostics.items():
                result[f"diag_{k}"] = v
        return result


def compute_d_jump_threshold(
    positive_distances: Sequence[float],
    percentile: float = 99.5,
    method: str = "linear",
) -> float:
    """
    Computes the outlier jump threshold D_jump as the P99.5 percentile
    across a pool of positive step distances.

    Args:
        positive_distances: Sequence of strictly positive Euclidean step distances.
        percentile: Percentile rank (default 99.5).
        method: Interpolation method (default 'linear').

    Returns:
        float: Frozen D_jump threshold.
    """
    if len(positive_distances) == 0:
        raise ValueError("Cannot compute D_jump from empty distance series")
    arr = np.asarray(positive_distances, dtype=np.float64)
    if np.any(arr <= 0):
        raise ValueError("D_jump must be computed strictly from positive step distances (d_i > 0)")
    return float(np.percentile(arr, percentile, method=method))


def extract_phase1_features(
    telemetry: Phase1ParsedTelemetry,
    d_jump: float,
) -> Phase1FeatureRecord:
    """
    Extracts the 11 approved Phase 1 behavioral features from parsed telemetry.

    Args:
        telemetry: Verified Phase1ParsedTelemetry instance.
        d_jump: Frozen jump threshold (in pixels) computed externally from training data.

    Returns:
        Phase1FeatureRecord containing the 11 feature values, observation counts, and diagnostics.
    """
    if d_jump <= 0 or not math.isfinite(d_jump):
        raise ValueError(f"d_jump must be a positive finite float, got {d_jump}")

    coords = telemetry.coords
    timestamps = telemetry.timestamps
    N = len(coords)
    N_trans = N - 1 if N > 0 else 0

    # 1. Compute displacements, Euclidean distances, and time deltas
    dxs = np.zeros(N_trans, dtype=np.float64)
    dys = np.zeros(N_trans, dtype=np.float64)
    dists = np.zeros(N_trans, dtype=np.float64)
    dts = np.zeros(N_trans, dtype=np.int64)

    for i in range(N_trans):
        dx = coords[i + 1][0] - coords[i][0]
        dy = coords[i + 1][1] - coords[i][1]
        dxs[i] = dx
        dys[i] = dy
        dists[i] = math.hypot(dx, dy)
        dts[i] = timestamps[i + 1] - timestamps[i]

    # 2. Identify Valid Observation Index Sets
    # I_dt+: positive intervals
    idx_pos_dt = np.where(dts > 0)[0]
    pos_dts = dts[idx_pos_dt].astype(np.float64)
    n_pos_dt = len(pos_dts)

    # I_d+: positive bounded distances: 0 < d_i <= d_jump
    mask_bounded_dist = (dists > 0) & (dists <= d_jump)
    idx_bounded_dist = np.where(mask_bounded_dist)[0]
    bounded_dists = dists[idx_bounded_dist]
    n_bounded_dist = len(bounded_dists)

    # Eligible speed steps: I_v = I_dt+ AND I_d+
    mask_speed = (dts > 0) & mask_bounded_dist
    idx_speed = np.where(mask_speed)[0]
    n_eligible_speed = len(idx_speed)
    if n_eligible_speed > 0:
        # Speed in pixels per second: d_i / (dt_i / 1000.0)
        speed_vals = dists[idx_speed] / (dts[idx_speed] / 1000.0)
    else:
        speed_vals = np.array([], dtype=np.float64)

    # Valid direction pairs:
    # I_turn = { i | step i is valid AND step i+1 is valid }
    # where valid step means: 0 < d_i <= d_jump AND dt_i > 0
    # Must be consecutive in sequence without bridging invalid/zero steps.
    is_step_valid = mask_speed  # (dts > 0) & (0 < dists <= d_jump)
    if N_trans > 1:
        mask_turn_pairs = is_step_valid[:-1] & is_step_valid[1:]
        idx_turn_pairs = np.where(mask_turn_pairs)[0]
        n_turn_pairs = len(idx_turn_pairs)
    else:
        idx_turn_pairs = np.array([], dtype=np.int64)
        n_turn_pairs = 0

    # Calculate angular differences for valid direction pairs
    turn_angles_exceed_45 = 0
    if n_turn_pairs > 0:
        for i in idx_turn_pairs:
            theta_i = math.atan2(dys[i], dxs[i])
            theta_next = math.atan2(dys[i + 1], dxs[i + 1])
            # Wrapped absolute angular difference in [0, pi]
            diff = abs(((theta_next - theta_i + math.pi) % (2.0 * math.pi)) - math.pi)
            if diff > (math.pi / 4.0):  # 45 degrees = pi/4 radians
                turn_angles_exceed_45 += 1

    # Counts
    n_moves = telemetry.n_moves
    n_clicks = telemetry.n_clicks
    n_scrolls = telemetry.n_scrolls

    # Diagnostic counts
    zero_dist_count = int(np.sum(dists == 0))
    extreme_jump_count = int(np.sum(dists > d_jump))
    duplicate_dt_count = int(np.sum(dts == 0))
    negative_dt_count = int(np.sum(dts < 0))

    # 3. Extract Each of the 11 Features with Strict N_min Gating
    features: Dict[str, float] = {}

    # Feature 1: clicks_per_1000_moves (N_min = 1 move)
    if n_moves >= PHASE1_N_MIN_THRESHOLDS["clicks_per_1000_moves"]:
        features["clicks_per_1000_moves"] = 1000.0 * (float(n_clicks) / float(n_moves))
    else:
        features["clicks_per_1000_moves"] = float("nan")

    # Feature 2: scrolls_per_1000_moves (N_min = 1 move)
    if n_moves >= PHASE1_N_MIN_THRESHOLDS["scrolls_per_1000_moves"]:
        features["scrolls_per_1000_moves"] = 1000.0 * (float(n_scrolls) / float(n_moves))
    else:
        features["scrolls_per_1000_moves"] = float("nan")

    # Feature 3: step_dist_median (N_min = 10 bounded distances)
    if n_bounded_dist >= PHASE1_N_MIN_THRESHOLDS["step_dist_median"]:
        features["step_dist_median"] = float(np.median(bounded_dists))
    else:
        features["step_dist_median"] = float("nan")

    # Feature 4: step_dist_iqr (N_min = 10 bounded distances)
    if n_bounded_dist >= PHASE1_N_MIN_THRESHOLDS["step_dist_iqr"]:
        p75 = float(np.percentile(bounded_dists, 75, method="linear"))
        p25 = float(np.percentile(bounded_dists, 25, method="linear"))
        features["step_dist_iqr"] = p75 - p25
    else:
        features["step_dist_iqr"] = float("nan")

    # Feature 5: dir_change_45_per_1000_pairs (N_min = 10 turn pairs)
    if n_turn_pairs >= PHASE1_N_MIN_THRESHOLDS["dir_change_45_per_1000_pairs"]:
        features["dir_change_45_per_1000_pairs"] = 1000.0 * (float(turn_angles_exceed_45) / float(n_turn_pairs))
    else:
        features["dir_change_45_per_1000_pairs"] = float("nan")

    # Feature 6: iei_median (N_min = 10 positive intervals)
    if n_pos_dt >= PHASE1_N_MIN_THRESHOLDS["iei_median"]:
        features["iei_median"] = float(np.median(pos_dts))
    else:
        features["iei_median"] = float("nan")

    # Feature 7: iei_p95 (N_min = 100 positive intervals)
    if n_pos_dt >= PHASE1_N_MIN_THRESHOLDS["iei_p95"]:
        features["iei_p95"] = float(np.percentile(pos_dts, 95, method="linear"))
    else:
        features["iei_p95"] = float("nan")

    # Feature 8: iei_cv (N_min = 10 positive intervals)
    if n_pos_dt >= PHASE1_N_MIN_THRESHOLDS["iei_cv"]:
        mean_dt = float(np.mean(pos_dts))
        std_dt = float(np.std(pos_dts, ddof=1))
        features["iei_cv"] = (std_dt / mean_dt) if mean_dt > 0 else float("nan")
    else:
        features["iei_cv"] = float("nan")

    # Feature 9: pauses_250_per_1000_intervals (N_min = 10 positive intervals)
    if n_pos_dt >= PHASE1_N_MIN_THRESHOLDS["pauses_250_per_1000_intervals"]:
        n_pauses = int(np.sum(pos_dts >= 250.0))
        features["pauses_250_per_1000_intervals"] = 1000.0 * (float(n_pauses) / float(n_pos_dt))
    else:
        features["pauses_250_per_1000_intervals"] = float("nan")

    # Feature 10: speed_median (N_min = 10 eligible speed steps)
    if n_eligible_speed >= PHASE1_N_MIN_THRESHOLDS["speed_median"]:
        features["speed_median"] = float(np.median(speed_vals))
    else:
        features["speed_median"] = float("nan")

    # Feature 11: speed_p95 (N_min = 100 eligible speed steps)
    if n_eligible_speed >= PHASE1_N_MIN_THRESHOLDS["speed_p95"]:
        features["speed_p95"] = float(np.percentile(speed_vals, 95, method="linear"))
    else:
        features["speed_p95"] = float("nan")

    observation_counts = {
        "n_moves": n_moves,
        "n_clicks": n_clicks,
        "n_scrolls": n_scrolls,
        "n_pos_intervals": n_pos_dt,
        "n_bounded_distances": n_bounded_dist,
        "n_turn_pairs": n_turn_pairs,
        "n_eligible_speed": n_eligible_speed,
    }

    diagnostics = {
        "zero_dist_count": zero_dist_count,
        "extreme_jump_count": extreme_jump_count,
        "duplicate_dt_count": duplicate_dt_count,
        "negative_dt_count": negative_dt_count,
        "wall_clock_span_ms": (timestamps[-1] - timestamps[0]) if N > 1 else 0,
        "d_jump_applied": d_jump,
    }

    return Phase1FeatureRecord(
        session_id=telemetry.session_id,
        features=features,
        observation_counts=observation_counts,
        diagnostics=diagnostics,
    )


def extract_features_for_sessions(
    sessions: Sequence[Any],
    d_jump: float,
) -> pd.DataFrame:
    """
    Extracts features for a collection of Phase1SessionRecord instances into a DataFrame.

    Args:
        sessions: Sequence of Phase1SessionRecord objects.
        d_jump: Frozen jump threshold in pixels.

    Returns:
        pd.DataFrame with session_id, label, split, and the 11 feature columns in frozen order.
    """
    rows = []
    for sess in sessions:
        telemetry = sess.load_telemetry()
        rec = extract_phase1_features(telemetry=telemetry, d_jump=d_jump)
        row = {
            "session_id": sess.session_id,
            "label": sess.label,
            "split": sess.split,
        }
        for fname in PHASE1_FEATURE_NAMES:
            row[fname] = rec.features[fname]
        rows.append(row)

    cols = ["session_id", "label", "split"] + list(PHASE1_FEATURE_NAMES)
    return pd.DataFrame(rows, columns=cols)
