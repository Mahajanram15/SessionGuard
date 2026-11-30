# CrossTrace Behavioral Integrity & Classification Audit Report

- **Session ID:** `sess_c63f733f96414aa2850c`
- **Generated At:** 2026-11-30T18:15:34.549898+00:00
- **Classification:** **UNCERTAIN**
- **Behavioral Integrity Score:** `0.525` [0.0 - 1.0]
- **Policy Decision:** `CHALLENGE`
- **Decision Reason:** Indeterminate risk spectrum (0.525): mixed behavioral signals detected.

---

## 1. Multi-Signal Classification & Model Output

| Metric | Value |
| :--- | :--- |
| **Active Model** | `experiment_a` |
| **Model Status** | `available` |
| **Model Version** | `3.4.1` |
| **Predicted Class** | `AUTOMATED` |
| **Human Probability** | `0.0341` |
| **Automated Probability** | `0.9659` |
| **Decision Threshold** | `0.5` |

### Multi-Signal Risk Decomposition

| Signal Component | Anomaly Score [0.0 - 1.0] | Description |
| :--- | :--- | :--- |
| **Browser Motor Dynamics** | `0.966` | Pointer velocity dispersion, acceleration, path curvature |
| **API Anomaly Score** | `0.350` | Repetitive endpoint consumption, client errors |
| **Sequence Transition** | `0.080` | Page dwell times, navigation without click actions |
| **API Structural Complexity** | `0.080` | Payload and query parameter complexity |
| **Interaction Frequency** | `0.750` | Events/sec and API request burstiness |
| **Cross-Layer Discordance** | `0.123` | Divergence between UI motor activity and backend requests |

---

## 2. Main Classification Reasons & Observations

### Primary Reasons
- Indeterminate risk spectrum (0.525): mixed behavioral signals detected.

### Human-Like Behavioral Observations
- [x] Organic curvilinear pointer trajectories (path straightness: 0.938).
- [x] Verified intentional click interaction (1 click(s) registered).
- [x] Natural reading scroll dynamics (1 scroll event(s) observed).
- [x] Physical keystroke cadence registered (6 key events, 3.3 cps).
- [x] Clean API response fidelity: 100% of recorded requests (2 calls) returned successful HTTP status.

### Suspicious Behavioral Observations
- [!] High-frequency API burst: 1 request(s) initiated with <100ms inter-call spacing.

### Telemetry Limitations & Signals Not Captured
- *Full multi-channel telemetry captured without channel dropouts.*

---

## 3. Session API Telemetry Records & Burst Analysis

> **Zero-Payload Privacy Policy:** Parameter values, JSON request payloads, authorization tokens, cookies, and passwords are never captured or stored.

- **Total API Calls Logged:** 2
- **Call Rate:** 2.00 calls/sec
- **Burst Count (<250ms):** 1
- **Rapid Burst Count (<100ms):** 1
- **Min Inter-Call Interval:** 50.0 ms
- **Mean Inter-Call Interval:** 50.0 ms
- **Unique Endpoints Visited:** 2

| Seq | Method | Endpoint | Status | Response Time | Timestamp (UTC) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `GET` | `/api/courses` | `200` | 49.1 ms | 2026-11-30T18:14:48.119602+00:00 |
| 2 | `GET` | `/api/courses/details` | `200` | 1197.8 ms | 2026-11-30T18:14:49.314758+00:00 |

---

## 4. Complete Behavioral Feature Vector (76 Features)

| Feature Name | Category | Value | Unit | Model Used | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `mouse_event_count` | Mouse Dynamics | **16.0000** | events | YES | Available |
| `mouse_session_duration_ms` | Mouse Dynamics | **495.0000** | ms | Diagnostic | Available |
| `mouse_total_distance_px` | Mouse Dynamics | **512.0000** | px | YES | Available |
| `mouse_mean_velocity` | Mouse Dynamics | **960.0000** | px/ms | YES | Available |
| `mouse_std_velocity` | Mouse Dynamics | **0.0000** | px/ms | YES | Available |
| `mouse_max_velocity` | Mouse Dynamics | **960.0000** | px/ms | YES | Available |
| `mouse_mean_acceleration` | Mouse Dynamics | **0.0000** | px/ms² | YES | Available |
| `mouse_std_acceleration` | Mouse Dynamics | **0.0000** | px/ms² | YES | Available |
| `mouse_max_acceleration` | Mouse Dynamics | **0.0000** | px/ms² | YES | Available |
| `mouse_direction_change_count` | Mouse Dynamics | **0.0000** | changes | YES | Available |
| `mouse_direction_change_rate` | Mouse Dynamics | **0.0000** | changes/px | YES | Available |
| `mouse_mean_direction_change` | Mouse Dynamics | **0.0000** | rad | YES | Available |
| `mouse_pause_count` | Mouse Dynamics | **0.0000** | pauses | YES | Available |
| `mouse_mean_pause_ms` | Mouse Dynamics | **0.0000** | ms | YES | Available |
| `mouse_max_pause_ms` | Mouse Dynamics | **0.0000** | ms | YES | Available |
| `mouse_path_straightness` | Mouse Dynamics | **0.9380** | ratio | YES | Available |
| `click_count` | Click Dynamics | **1.0000** | clicks | YES | Available |
| `click_rate` | Click Dynamics | **0.5556** | clicks/s | YES | Available |
| `mean_click_interval_ms` | Click Dynamics | **550.0000** | ms | YES | Available |
| `std_click_interval_ms` | Click Dynamics | **0.0000** | ms | YES | Available |
| `min_click_interval_ms` | Click Dynamics | **550.0000** | ms | YES | Available |
| `max_click_interval_ms` | Click Dynamics | **550.0000** | ms | YES | Available |
| `double_click_rate` | Click Dynamics | **0.0000** | ratio | Diagnostic | Available |
| `button_click_ratio` | Click Dynamics | **1.0000** | ratio | YES | Available |
| `link_click_ratio` | Click Dynamics | **0.0000** | ratio | YES | Available |
| `input_click_ratio` | Click Dynamics | **0.0000** | ratio | YES | Available |
| `other_click_ratio` | Click Dynamics | **0.0000** | ratio | YES | Available |
| `key_event_count` | Keystroke Dynamics | **6.0000** | keys | YES | Available |
| `mean_dwell_ms` | Keystroke Dynamics | **70.0000** | ms | YES | Available |
| `std_dwell_ms` | Keystroke Dynamics | **0.0000** | ms | YES | Available |
| `min_dwell_ms` | Keystroke Dynamics | **70.0000** | ms | YES | Available |
| `max_dwell_ms` | Keystroke Dynamics | **70.0000** | ms | YES | Available |
| `mean_flight_ms` | Keystroke Dynamics | **50.0000** | ms | YES | Available |
| `std_flight_ms` | Keystroke Dynamics | **0.0000** | ms | YES | Available |
| `min_flight_ms` | Keystroke Dynamics | **50.0000** | ms | YES | Available |
| `max_flight_ms` | Keystroke Dynamics | **50.0000** | ms | YES | Available |
| `mean_inter_key_interval_ms` | Keystroke Dynamics | **120.0000** | ms | YES | Available |
| `std_inter_key_interval_ms` | Keystroke Dynamics | **0.0000** | ms | YES | Available |
| `typing_speed` | Keystroke Dynamics | **3.3333** | char/s | YES | Available |
| `backspace_rate` | Keystroke Dynamics | **0.0000** | ratio | Diagnostic | Available |
| `paste_rate` | Keystroke Dynamics | **0.0000** | ratio | Diagnostic | Available |
| `scroll_event_count` | Scroll Patterns | **1.0000** | scrolls | YES | Available |
| `total_scroll_distance` | Scroll Patterns | **220.0000** | px | YES | Available |
| `mean_scroll_velocity` | Scroll Patterns | **1500.0000** | px/ms | YES | Available |
| `std_scroll_velocity` | Scroll Patterns | **0.0000** | px/ms | YES | Available |
| `max_scroll_velocity` | Scroll Patterns | **1500.0000** | px/ms | YES | Available |
| `upward_scroll_ratio` | Scroll Patterns | **0.0000** | ratio | YES | Available |
| `downward_scroll_ratio` | Scroll Patterns | **1.0000** | ratio | YES | Available |
| `scroll_direction_change_count` | Scroll Patterns | **0.0000** | changes | YES | Available |
| `mean_scroll_interval_ms` | Scroll Patterns | **100.0000** | ms | YES | Available |
| `scroll_burst_count` | Scroll Patterns | **1.0000** | bursts | YES | Available |
| `navigation_count` | Navigation & Routing | **1.0000** | routes | YES | Available |
| `unique_route_count` | Navigation & Routing | **1.0000** | unique | YES | Available |
| `mean_page_dwell_ms` | Navigation & Routing | **1800.0000** | ms | YES | Available |
| `std_page_dwell_ms` | Navigation & Routing | **0.0000** | ms | YES | Available |
| `min_page_dwell_ms` | Navigation & Routing | **1800.0000** | ms | YES | Available |
| `max_page_dwell_ms` | Navigation & Routing | **1800.0000** | ms | YES | Available |
| `navigation_rate` | Navigation & Routing | **0.5556** | routes/min | YES | Available |
| `repeated_route_count` | Navigation & Routing | **0.0000** | routes | YES | Available |
| `route_repetition_ratio` | Navigation & Routing | **0.0000** | ratio | YES | Available |
| `visibility_event_count` | Visibility & Focus | **Unavailable** | events | YES | Unavailable |
| `hidden_event_count` | Visibility & Focus | **Unavailable** | events | Diagnostic | Unavailable |
| `focus_event_count` | Visibility & Focus | **Unavailable** | events | Diagnostic | Unavailable |
| `blur_event_count` | Visibility & Focus | **Unavailable** | events | Diagnostic | Unavailable |
| `total_time_away_ms` | Visibility & Focus | **Unavailable** | ms | YES | Unavailable |
| `mean_time_away_ms` | Visibility & Focus | **Unavailable** | ms | YES | Unavailable |
| `max_time_away_ms` | Visibility & Focus | **Unavailable** | ms | Diagnostic | Unavailable |
| `time_away_ratio` | Visibility & Focus | **Unavailable** | ratio | Diagnostic | Unavailable |
| `session_duration_ms` | Cross-Channel Ratios | **1800.0000** | ms | Diagnostic | Available |
| `total_behavior_event_count` | Cross-Channel Ratios | **25.0000** | events | YES | Available |
| `events_per_second` | Cross-Channel Ratios | **13.8889** | events/s | YES | Available |
| `active_behavior_duration_ms` | Cross-Channel Ratios | **1250.0000** | ms | Diagnostic | Available |
| `interaction_density` | Cross-Channel Ratios | **20.0000** | events/ms | Diagnostic | Available |
| `mouse_to_click_ratio` | Cross-Channel Ratios | **16.0000** | ratio | YES | Available |
| `click_to_navigation_ratio` | Cross-Channel Ratios | **1.0000** | ratio | YES | Available |
| `navigation_to_session_ratio` | Cross-Channel Ratios | **33.3333** | ratio | YES | Available |

---

*Confidential Security Report — Generated by CrossTrace Behavioral Integrity Verification System.*