"""
CrossTrace Enclave 2: Programmatic Adversarial Synthetic Profile Generator.

Generates 4 distinct adversarial automated bot profiles designed to specifically challenge
the behavioral features that trivially separate baseline non-adversarial bots from humans:
1. Profile A: Multi-Segment Spline Bot (Challenges straightness, direction changes, curvature)
2. Profile B: Log-Normal Pausing Bot (Challenges zero-pause signatures with human-like pause distributions)
3. Profile C: Fast Fitts' Law Bot (Challenges constant-velocity shortcuts with ballistic kinematic curves)
4. Profile D: Headless / API-Only Bot (Challenges modality presence and missing-channel masking)

Guarantees:
- Purely programmatic generation using mathematical models (Bézier curves, Fitts' law, log-normal distributions).
- Zero dependency on or perturbation of human session trajectories.
- Exactly 10 sessions per profile (40 sessions total).
- Deterministic reproducibility using explicit seeds and unique session IDs.
- Feature extraction using the canonical BehavioralFeatureExtractor engine.
- Complete isolation from baseline training data and production artifacts.
"""

from typing import Dict, List, Tuple, Any, Optional
import os
import json
import math
import random
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from ml.features.extractor import BehavioralFeatureExtractor, FEATURE_COLUMNS


# Dedicated Enclave 2 Directory
DEFAULT_ENCLAVE2_DATA_DIR: str = "ml/data/enclave2"

# Profile Identifiers
PROFILE_SPLINE: str = "multi_segment_spline"
PROFILE_LOGNORMAL: str = "lognormal_pausing"
PROFILE_FITTS: str = "fast_fitts_law"
PROFILE_API_HEADLESS: str = "headless_api_only"

ALL_PROFILES: Tuple[str, ...] = (
    PROFILE_SPLINE,
    PROFILE_LOGNORMAL,
    PROFILE_FITTS,
    PROFILE_API_HEADLESS,
)


class Enclave2AdversarialGenerator:
    """
    Synthesizes adversarial behavioral sessions matching the four Enclave 2 profiles.
    """

    def __init__(self, viewport_width: int = 1280, viewport_height: int = 800):
        self.vw = viewport_width
        self.vh = viewport_height

    def generate_spline_session(
        self,
        session_id: str,
        seed: int,
        base_timestamp_ms: int = 1700000000000,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Profile A: Multi-Segment Spline Bot.
        Generates smooth, multi-segment cursor trajectories using cubic Bézier splines
        with randomized lateral control points to produce non-straight paths (S in [0.15, 0.45])
        and variable segment velocities.
        """
        rng = random.Random(seed)
        events: List[Dict[str, Any]] = []
        t = base_timestamp_ms

        # Initial navigation
        events.append({
            "event_type": "navigation",
            "client_timestamp": t,
            "event_data": {
                "path": "/products/catalog",
                "referrer": "/",
                "dwell_time_ms": 0,
                "sequence_number": 1,
            },
        })
        t += rng.randint(250, 400)

        # Generate 4 waypoints across the screen
        waypoints = [
            (rng.uniform(100, 300), rng.uniform(100, 250)),
            (rng.uniform(400, 700), rng.uniform(200, 450)),
            (rng.uniform(300, 600), rng.uniform(450, 650)),
            (rng.uniform(700, 1000), rng.uniform(300, 550)),
        ]

        prev_angle = None
        prev_velocity = 200.0

        for seg_idx in range(len(waypoints) - 1):
            p0 = waypoints[seg_idx]
            p3 = waypoints[seg_idx + 1]

            chord_dx = p3[0] - p0[0]
            chord_dy = p3[1] - p0[1]
            chord_dist = math.hypot(chord_dx, chord_dy)

            # Normal vector perpendicular to chord
            nx = -chord_dy / chord_dist if chord_dist > 0 else 0.0
            ny = chord_dx / chord_dist if chord_dist > 0 else 1.0

            # Cubic Bézier control points with significant lateral curvature
            curv_mag = rng.uniform(45.0, 95.0) * (1 if rng.random() > 0.5 else -1)
            p1 = (
                p0[0] + 0.33 * chord_dx + nx * curv_mag * 0.8,
                p0[1] + 0.33 * chord_dy + ny * curv_mag * 0.8,
            )
            p2 = (
                p0[0] + 0.67 * chord_dx + nx * curv_mag * 1.1,
                p0[1] + 0.67 * chord_dy + ny * curv_mag * 1.1,
            )

            steps = rng.randint(18, 26)
            prev_x, prev_y = p0

            # Variable speed across segment
            base_speed = rng.uniform(350.0, 750.0)

            for step in range(1, steps + 1):
                u = step / float(steps)
                # Cubic Bézier: (1-u)^3 P0 + 3(1-u)^2 u P1 + 3(1-u) u^2 P2 + u^3 P3
                bx = (1 - u)**3 * p0[0] + 3 * (1 - u)**2 * u * p1[0] + 3 * (1 - u) * u**2 * p2[0] + u**3 * p3[0]
                by = (1 - u)**3 * p0[1] + 3 * (1 - u)**2 * u * p1[1] + 3 * (1 - u) * u**2 * p2[1] + u**3 * p3[1]

                step_dist = math.hypot(bx - prev_x, by - prev_y)
                # Bell-shaped velocity modulation along curve
                speed_mod = math.sin(u * math.pi) * 0.6 + 0.7
                curr_vel = base_speed * speed_mod

                # dt in milliseconds (~30 Hz sampling)
                dt_step = rng.randint(28, 38)
                t += dt_step

                accel = (curr_vel - prev_velocity) / (dt_step / 1000.0)
                curr_angle = math.degrees(math.atan2(by - prev_y, bx - prev_x)) if step_dist > 0 else 0.0

                if prev_angle is not None:
                    ang_diff = abs(curr_angle - prev_angle)
                    if ang_diff > 180.0:
                        ang_diff = 360.0 - ang_diff
                else:
                    ang_diff = 0.0

                events.append({
                    "event_type": "mouse_move",
                    "client_timestamp": t,
                    "event_data": {
                        "x": round(bx, 1),
                        "y": round(by, 1),
                        "distance_px": round(step_dist, 2),
                        "time_delta_ms": dt_step,
                        "velocity_px_s": round(curr_vel, 2),
                        "acceleration_px_s2": round(accel, 2),
                        "angle_degrees": round(curr_angle, 1),
                        "direction_change_deg": round(ang_diff, 1),
                    },
                })

                prev_x, prev_y = bx, by
                prev_angle = curr_angle
                prev_velocity = curr_vel

            # Click at endpoint of segment
            t += rng.randint(40, 90)
            tag = "BUTTON" if seg_idx == 0 else ("A" if seg_idx == 1 else "INPUT")
            events.append({
                "event_type": "mouse_click",
                "client_timestamp": t,
                "event_data": {
                    "x": round(prev_x, 1),
                    "y": round(prev_y, 1),
                    "target_tag": tag,
                    "button": 0,
                },
            })
            t += rng.randint(120, 250)

        # Add modest scroll activity
        for _ in range(2):
            t += rng.randint(150, 300)
            events.append({
                "event_type": "scroll",
                "client_timestamp": t,
                "event_data": {
                    "delta_y": float(rng.randint(80, 200)),
                    "velocity_px_s": float(rng.uniform(250, 450)),
                    "time_delta_ms": 33.0,
                },
            })

        scenario_meta = {
            "profile_type": PROFILE_SPLINE,
            "session_id": session_id,
            "generator_seed": seed,
            "scenario_parameters": {
                "num_waypoints": len(waypoints),
                "curvature_range": [45.0, 95.0],
                "base_speed_range": [350.0, 750.0],
            },
            "targeted_features": [
                "mouse_path_straightness",
                "mouse_mean_direction_change",
                "mouse_direction_change_rate",
                "mouse_std_velocity",
                "mouse_std_acceleration",
            ],
        }
        return events, scenario_meta

    def generate_lognormal_pausing_session(
        self,
        session_id: str,
        seed: int,
        base_timestamp_ms: int = 1700000000000,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Profile B: Log-Normal Pausing Bot.
        Introduces variable movement pauses using a log-normal timing distribution
        (mu=6.8, sigma=0.75, median ~897ms, range [150, 4500]ms) to eliminate the
        zero-pause automated signature.
        """
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        events: List[Dict[str, Any]] = []
        t = base_timestamp_ms

        events.append({
            "event_type": "navigation",
            "client_timestamp": t,
            "event_data": {"path": "/checkout/review", "referrer": "/cart", "dwell_time_ms": 0, "sequence_number": 1},
        })
        t += rng.randint(300, 500)

        # 6 interaction bouts separated by log-normal pauses
        curr_x, curr_y = rng.uniform(150, 250), rng.uniform(150, 250)
        pauses_recorded: List[float] = []

        for bout_idx in range(6):
            target_x = rng.uniform(150, 1100)
            target_y = rng.uniform(150, 700)
            steps = rng.randint(12, 18)

            dx = (target_x - curr_x) / steps
            dy = (target_y - curr_y) / steps

            prev_angle = None
            prev_v = 300.0

            for s in range(steps):
                curr_x += dx + rng.gauss(0, 1.5)
                curr_y += dy + rng.gauss(0, 1.5)
                dist = math.hypot(dx, dy)
                dt_step = rng.randint(28, 36)
                t += dt_step
                vel = dist / (dt_step / 1000.0)
                accel = (vel - prev_v) / (dt_step / 1000.0)
                angle = math.degrees(math.atan2(dy, dx))
                dc = abs(angle - prev_angle) if prev_angle is not None else 0.0

                events.append({
                    "event_type": "mouse_move",
                    "client_timestamp": t,
                    "event_data": {
                        "x": round(curr_x, 1),
                        "y": round(curr_y, 1),
                        "distance_px": round(dist, 2),
                        "time_delta_ms": dt_step,
                        "velocity_px_s": round(vel, 2),
                        "acceleration_px_s2": round(accel, 2),
                        "angle_degrees": round(angle, 1),
                        "direction_change_deg": round(dc, 1),
                    },
                })
                prev_angle = angle
                prev_v = vel

            # Inter-bout pause sampled from log-normal distribution: ln(tau) ~ N(mu=6.8, sigma=0.75)
            pause_ms = float(np_rng.lognormal(mean=6.8, sigma=0.75))
            pause_ms = max(150.0, min(pause_ms, 4500.0))
            pauses_recorded.append(round(pause_ms, 1))

            # Apply pause delay before next movement update (triggers extractor pause detector dt > 100)
            t += int(pause_ms)

            # Record a stationary/idle update with elapsed pause time
            events.append({
                "event_type": "mouse_move",
                "client_timestamp": t,
                "event_data": {
                    "x": round(curr_x, 1),
                    "y": round(curr_y, 1),
                    "distance_px": 0.0,
                    "time_delta_ms": round(pause_ms, 1),
                    "velocity_px_s": 0.0,
                    "acceleration_px_s2": 0.0,
                    "angle_degrees": 0.0,
                    "direction_change_deg": 0.0,
                },
            })

            # Click after pause
            events.append({
                "event_type": "mouse_click",
                "client_timestamp": t + 40,
                "event_data": {"x": round(curr_x, 1), "y": round(curr_y, 1), "target_tag": "BUTTON", "button": 0},
            })
            t += 40

        scenario_meta = {
            "profile_type": PROFILE_LOGNORMAL,
            "session_id": session_id,
            "generator_seed": seed,
            "scenario_parameters": {
                "lognormal_mu": 6.8,
                "lognormal_sigma": 0.75,
                "num_pauses": len(pauses_recorded),
                "pauses_ms": pauses_recorded,
                "mean_pause_ms": round(float(np.mean(pauses_recorded)), 1),
            },
            "targeted_features": [
                "mouse_mean_pause_ms",
                "mean_click_interval_ms",
                "std_click_interval_ms",
            ],
        }
        return events, scenario_meta

    def generate_fitts_law_session(
        self,
        session_id: str,
        seed: int,
        base_timestamp_ms: int = 1700000000000,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Profile C: Fast Fitts' Law Bot.
        Target-directed movements governed by Fitts' Law movement-time relationship:
        MT = a + b * log2(1 + D/W).
        Velocity follows an asymmetric ballistic profile (peak at ~35% distance)
        with high velocity standard deviation and acceleration variance.
        """
        rng = random.Random(seed)
        events: List[Dict[str, Any]] = []
        t = base_timestamp_ms

        events.append({
            "event_type": "navigation",
            "client_timestamp": t,
            "event_data": {"path": "/cart", "referrer": "/", "dwell_time_ms": 0, "sequence_number": 1},
        })
        t += rng.randint(200, 350)

        # 5 distinct target movements
        curr_x, curr_y = rng.uniform(200, 350), rng.uniform(200, 350)
        fitts_records: List[Dict[str, float]] = []

        a_fitts = 110.0  # ms intercept
        b_fitts = 135.0  # ms/bit slope

        # Cumulative distance lookup for asymmetric ballistic profile v(u) ~ u^1.2 * (1-u)^2.0
        u_grid = np.linspace(0, 1, 101)
        v_grid = (u_grid**1.2) * ((1.0 - u_grid)**2.0)
        s_grid = np.cumsum(v_grid)
        s_grid /= s_grid[-1]

        for tgt_idx in range(5):
            tgt_x = rng.uniform(150, 1150)
            tgt_y = rng.uniform(150, 750)
            dist_D = math.hypot(tgt_x - curr_x, tgt_y - curr_y)
            tgt_width_W = rng.uniform(35.0, 75.0)

            # Fitts' Law: MT = a + b * log2(1 + D/W)
            idx_difficulty = math.log2(1.0 + dist_D / tgt_width_W)
            mt_expected = a_fitts + b_fitts * idx_difficulty + rng.gauss(0, 20.0)
            mt_expected = max(280.0, mt_expected)

            fitts_records.append({
                "distance": round(dist_D, 1),
                "width": round(tgt_width_W, 1),
                "index_difficulty": round(idx_difficulty, 2),
                "movement_time_ms": round(mt_expected, 1),
            })

            # Time step count based on MT (~32ms per step)
            steps = max(12, int(round(mt_expected / 32.0)))
            step_dt = mt_expected / float(steps)

            prev_x, prev_y = curr_x, curr_y
            prev_v = 0.0
            prev_angle = None

            # Ballistic velocity curve with asymmetric acceleration
            u_steps = np.linspace(0, 1, steps + 1)
            dist_fractions = np.interp(u_steps, u_grid, s_grid)

            for s in range(1, steps + 1):
                prog = float(dist_fractions[s])
                arc_offset = math.sin(prog * math.pi) * rng.uniform(15.0, 35.0)

                chord_x = curr_x + (tgt_x - curr_x) * prog
                chord_y = curr_y + (tgt_y - curr_y) * prog

                # Perpendicular lateral component
                norm_x = -(tgt_y - curr_y) / dist_D if dist_D > 0 else 0.0
                norm_y = (tgt_x - curr_x) / dist_D if dist_D > 0 else 1.0

                step_x = chord_x + norm_x * arc_offset
                step_y = chord_y + norm_y * arc_offset

                step_dist = math.hypot(step_x - prev_x, step_y - prev_y)
                dt_int = int(round(step_dt))
                t += dt_int

                vel = (step_dist / (dt_int / 1000.0)) if dt_int > 0 else 0.0
                accel = ((vel - prev_v) / (dt_int / 1000.0)) if dt_int > 0 else 0.0
                angle = math.degrees(math.atan2(step_y - prev_y, step_x - prev_x)) if step_dist > 0 else 0.0
                dc = abs(angle - prev_angle) if prev_angle is not None else 0.0
                if dc > 180.0:
                    dc = 360.0 - dc

                events.append({
                    "event_type": "mouse_move",
                    "client_timestamp": t,
                    "event_data": {
                        "x": round(step_x, 1),
                        "y": round(step_y, 1),
                        "distance_px": round(step_dist, 2),
                        "time_delta_ms": dt_int,
                        "velocity_px_s": round(vel, 2),
                        "acceleration_px_s2": round(accel, 2),
                        "angle_degrees": round(angle, 1),
                        "direction_change_deg": round(dc, 1),
                    },
                })
                prev_x, prev_y = step_x, step_y
                prev_v = vel
                prev_angle = angle

            curr_x, curr_y = tgt_x, tgt_y
            t += rng.randint(30, 70)
            events.append({
                "event_type": "mouse_click",
                "client_timestamp": t,
                "event_data": {"x": round(curr_x, 1), "y": round(curr_y, 1), "target_tag": "BUTTON", "button": 0},
            })
            t += rng.randint(80, 180)

        scenario_meta = {
            "profile_type": PROFILE_FITTS,
            "session_id": session_id,
            "generator_seed": seed,
            "scenario_parameters": {
                "fitts_a": a_fitts,
                "fitts_b": b_fitts,
                "targets_count": len(fitts_records),
                "targets": fitts_records,
            },
            "targeted_features": [
                "mouse_std_velocity",
                "mouse_std_acceleration",
                "mouse_path_straightness",
            ],
        }
        return events, scenario_meta

    def generate_headless_api_session(
        self,
        session_id: str,
        seed: int,
        base_timestamp_ms: int = 1700000000000,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Profile D: Headless / API-Only Bot.
        Generates rapid programmatic API and navigation bursts with ZERO mouse,
        zero keystroke, and zero scroll telemetry. Tests masked missing-modality
        handling and uncalibrated zero-evidence model behavior.
        """
        rng = random.Random(seed)
        events: List[Dict[str, Any]] = []
        t = base_timestamp_ms

        endpoints = [
            "/api/v1/auth/token",
            "/api/v1/catalog/items",
            "/api/v1/catalog/items?category=deals",
            "/api/v1/catalog/items?id=1042",
            "/api/v1/cart/items",
            "/api/v1/checkout/shipping-rates",
            "/api/v1/checkout/validate",
        ]

        num_calls = rng.randint(8, 14)
        intervals: List[int] = []

        for seq in range(1, num_calls + 1):
            ep = endpoints[(seq - 1) % len(endpoints)]
            events.append({
                "event_type": "navigation",
                "client_timestamp": t,
                "event_data": {
                    "path": ep,
                    "referrer": endpoints[(seq - 2) % len(endpoints)] if seq > 1 else "",
                    "dwell_time_ms": 0,
                    "sequence_number": seq,
                },
            })

            # Rapid API intervals (45ms to 120ms with rare 250ms pause)
            dt_req = rng.choice([45, 55, 70, 85, 110, 240])
            intervals.append(dt_req)
            t += dt_req

        scenario_meta = {
            "profile_type": PROFILE_API_HEADLESS,
            "session_id": session_id,
            "generator_seed": seed,
            "scenario_parameters": {
                "num_api_calls": num_calls,
                "request_intervals_ms": intervals,
                "mean_interval_ms": round(float(np.mean(intervals)), 1),
                "has_mouse": False,
                "has_keystrokes": False,
                "has_scroll": False,
            },
            "targeted_features": [
                "has_mouse_movement",
                "has_keystrokes",
                "has_scroll",
            ],
        }
        return events, scenario_meta

    def generate_profile_session(
        self,
        profile_type: str,
        session_id: str,
        seed: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Dispatch generation by profile identifier."""
        if profile_type == PROFILE_SPLINE:
            return self.generate_spline_session(session_id, seed)
        elif profile_type == PROFILE_LOGNORMAL:
            return self.generate_lognormal_pausing_session(session_id, seed)
        elif profile_type == PROFILE_FITTS:
            return self.generate_fitts_law_session(session_id, seed)
        elif profile_type == PROFILE_API_HEADLESS:
            return self.generate_headless_api_session(session_id, seed)
        else:
            raise ValueError(f"Unknown profile_type: {profile_type}. Allowed: {ALL_PROFILES}")


def generate_enclave2_dataset(
    output_dir: str = DEFAULT_ENCLAVE2_DATA_DIR,
    sessions_per_profile: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generates the complete 40-session Enclave 2 adversarial benchmark.
    Writes:
    - {output_dir}/adversarial_features.csv (Extracted 76-feature vectors + label=1)
    - {output_dir}/adversarial_metadata.csv (Session tracking and scenario parameters)
    - {output_dir}/sessions/{session_id}.json (Raw event telemetry traces)
    """
    os.makedirs(output_dir, exist_ok=True)
    sessions_dir = os.path.join(output_dir, "sessions")
    os.makedirs(sessions_dir, exist_ok=True)

    generator = Enclave2AdversarialGenerator()
    features_rows: List[Dict[str, Any]] = []
    metadata_rows: List[Dict[str, Any]] = []

    profile_configs = [
        (PROFILE_SPLINE, "adv_spline", 101, "ADVERSARIAL_SPLINE"),
        (PROFILE_LOGNORMAL, "adv_lognormal", 201, "ADVERSARIAL_LOGNORMAL"),
        (PROFILE_FITTS, "adv_fitts", 301, "ADVERSARIAL_FITTS"),
        (PROFILE_API_HEADLESS, "adv_api", 401, "ADVERSARIAL_API_HEADLESS"),
    ]

    for prof_type, prefix, start_seed, condition_str in profile_configs:
        for idx in range(1, sessions_per_profile + 1):
            session_id = f"{prefix}_{idx:03d}"
            seed = start_seed + (idx - 1)

            # Generate raw synthetic telemetry
            events, scenario_meta = generator.generate_profile_session(prof_type, session_id, seed)

            # Persist raw session JSON for complete auditability
            session_file = os.path.join(sessions_dir, f"{session_id}.json")
            with open(session_file, "w", encoding="utf-8") as f:
                json.dump({
                    "session_id": session_id,
                    "metadata": scenario_meta,
                    "event_count": len(events),
                    "events": events,
                }, f, indent=2)

            # Extract canonical features using official BehavioralFeatureExtractor
            extracted_features = BehavioralFeatureExtractor.extract_features(events)
            extracted_features["label"] = 1  # Adversarial bots are automated (label=1)
            features_rows.append(extracted_features)

            # Construct audit metadata row
            meta_record = {
                "session_id": session_id,
                "participant_id": f"bot_{session_id}",
                "task_id": f"TASK_{prof_type.upper()}",
                "collection_mode": "AUTOMATED_ADVERSARIAL",
                "automation_condition": condition_str,
                "profile_type": prof_type,
                "generator_seed": seed,
                "scenario_parameters": json.dumps(scenario_meta["scenario_parameters"]),
                "feature_provenance": "enclave2_programmatic_generator",
                "label": 1,
                "collection_timestamp": datetime.now(timezone.utc).isoformat(),
                "event_count": len(events),
            }
            metadata_rows.append(meta_record)

    df_features = pd.DataFrame(features_rows)
    df_metadata = pd.DataFrame(metadata_rows)

    # Ensure canonical column ordering
    ordered_feature_cols = [c for c in FEATURE_COLUMNS if c in df_features.columns]
    if "label" not in ordered_feature_cols:
        ordered_feature_cols.append("label")
    df_features = df_features[ordered_feature_cols]

    # Save CSVs
    feat_csv_path = os.path.join(output_dir, "adversarial_features.csv")
    meta_csv_path = os.path.join(output_dir, "adversarial_metadata.csv")

    df_features.to_csv(feat_csv_path, index=False)
    df_metadata.to_csv(meta_csv_path, index=False)

    return df_features, df_metadata


if __name__ == "__main__":
    df_f, df_m = generate_enclave2_dataset()
    print(f"Generated Enclave 2 dataset: {len(df_f)} sessions across {df_m['profile_type'].nunique()} profiles.")
