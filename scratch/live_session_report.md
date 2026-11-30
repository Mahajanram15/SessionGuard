# CrossTrace Behavioral Integrity & Classification Audit Report

- **Session ID:** `sess_54dc2e944c034ca78098`
- **Generated At:** 2026-11-30T16:38:45.905238+00:00
- **Classification:** **HUMAN**
- **Behavioral Integrity Score:** `0.083` [0.0 - 1.0]
- **Policy Decision:** `ALLOW`
- **Decision Reason:** Normal correlated behavioral dynamics: low automated probability (0.083).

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
| **Browser Motor Dynamics** | `0.120` | Pointer velocity dispersion, acceleration, path curvature |
| **API Anomaly Score** | `0.050` | Repetitive endpoint consumption, client errors |
| **Sequence Transition** | `0.080` | Page dwell times, navigation without click actions |
| **API Structural Complexity** | `0.080` | Payload and query parameter complexity |
| **Interaction Frequency** | `0.050` | Events/sec and API request burstiness |
| **Cross-Layer Discordance** | `0.014` | Divergence between UI motor activity and backend requests |

---

## 2. Main Classification Reasons & Observations

### Primary Reasons
- Normal correlated behavioral dynamics: low automated probability (0.083).

### Human-Like Behavioral Observations
- [x] Natural motor velocity variance observed (dispersion: 150.806 px/ms).
- [x] Organic curvilinear pointer trajectories (path straightness: 0.139).
- [x] Verified intentional click interaction (4 click(s) registered).
- [x] Natural reading scroll dynamics (2 scroll event(s) observed).
- [x] Physical keystroke cadence registered (7 key events, 0.5 cps).
- [x] Clean API response fidelity: 100% of recorded requests (1 calls) returned successful HTTP status.

### Suspicious Behavioral Observations
- *No automated anomaly or suspicious patterns identified.*

### Telemetry Limitations & Signals Not Captured
- *Full multi-channel telemetry captured without channel dropouts.*

---

## 3. Session API Telemetry Records & Burst Analysis

> **Zero-Payload Privacy Policy:** Parameter values, JSON request payloads, authorization tokens, cookies, and passwords are never captured or stored.

- **Total API Calls Logged:** 1
- **Call Rate:** 1.00 calls/sec
- **Burst Count (<250ms):** 0
- **Rapid Burst Count (<100ms):** 0
- **Min Inter-Call Interval:** N/A ms
- **Mean Inter-Call Interval:** N/A ms
- **Unique Endpoints Visited:** 1

| Seq | Method | Endpoint | Status | Response Time | Timestamp (UTC) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `GET` | `/api/courses/search` | `200` | 88.5 ms | 2026-11-30T16:37:32.858130+00:00 |

---

## 4. Complete Behavioral Feature Vector (76 Features)

| Feature Name | Category | Value | Unit | Model Used | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `mouse_event_count` | Mouse Dynamics | **39.0000** | events | YES | Available |
| `mouse_session_duration_ms` | Mouse Dynamics | **14419.0000** | ms | Diagnostic | Available |
| `mouse_total_distance_px` | Mouse Dynamics | **1587.6000** | px | YES | Available |
| `mouse_mean_velocity` | Mouse Dynamics | **319.6872** | px/ms | YES | Available |
| `mouse_std_velocity` | Mouse Dynamics | **150.8058** | px/ms | YES | Available |
| `mouse_max_velocity` | Mouse Dynamics | **674.1000** | px/ms | YES | Available |
| `mouse_mean_acceleration` | Mouse Dynamics | **347.6308** | px/ms² | YES | Available |
| `mouse_std_acceleration` | Mouse Dynamics | **1838.5265** | px/ms² | YES | Available |
| `mouse_max_acceleration` | Mouse Dynamics | **8158.4000** | px/ms² | YES | Available |
| `mouse_direction_change_count` | Mouse Dynamics | **9.0000** | changes | YES | Available |
| `mouse_direction_change_rate` | Mouse Dynamics | **0.6242** | changes/px | YES | Available |
| `mouse_mean_direction_change` | Mouse Dynamics | **83.1778** | rad | YES | Available |
| `mouse_pause_count` | Mouse Dynamics | **5.0000** | pauses | YES | Available |
| `mouse_mean_pause_ms` | Mouse Dynamics | **2550.4000** | ms | YES | Available |
| `mouse_max_pause_ms` | Mouse Dynamics | **5435.0000** | ms | YES | Available |
| `mouse_path_straightness` | Mouse Dynamics | **0.1392** | ratio | YES | Available |
| `click_count` | Click Dynamics | **4.0000** | clicks | YES | Available |
| `click_rate` | Click Dynamics | **0.2594** | clicks/s | YES | Available |
| `mean_click_interval_ms` | Click Dynamics | **4083.0000** | ms | YES | Available |
| `std_click_interval_ms` | Click Dynamics | **1069.5647** | ms | YES | Available |
| `min_click_interval_ms` | Click Dynamics | **2810.0000** | ms | YES | Available |
| `max_click_interval_ms` | Click Dynamics | **5427.0000** | ms | YES | Available |
| `double_click_rate` | Click Dynamics | **0.0000** | ratio | Diagnostic | Available |
| `button_click_ratio` | Click Dynamics | **0.0000** | ratio | YES | Available |
| `link_click_ratio` | Click Dynamics | **0.0000** | ratio | YES | Available |
| `input_click_ratio` | Click Dynamics | **0.2500** | ratio | YES | Available |
| `other_click_ratio` | Click Dynamics | **0.7500** | ratio | YES | Available |
| `key_event_count` | Keystroke Dynamics | **7.0000** | keys | YES | Available |
| `mean_dwell_ms` | Keystroke Dynamics | **99.8571** | ms | YES | Available |
| `std_dwell_ms` | Keystroke Dynamics | **35.5465** | ms | YES | Available |
| `min_dwell_ms` | Keystroke Dynamics | **15.0000** | ms | YES | Available |
| `max_dwell_ms` | Keystroke Dynamics | **131.0000** | ms | YES | Available |
| `mean_flight_ms` | Keystroke Dynamics | **134.1667** | ms | YES | Available |
| `std_flight_ms` | Keystroke Dynamics | **5.3359** | ms | YES | Available |
| `min_flight_ms` | Keystroke Dynamics | **126.0000** | ms | YES | Available |
| `max_flight_ms` | Keystroke Dynamics | **142.0000** | ms | YES | Available |
| `mean_inter_key_interval_ms` | Keystroke Dynamics | **0.0000** | ms | YES | Available |
| `std_inter_key_interval_ms` | Keystroke Dynamics | **0.0000** | ms | YES | Available |
| `typing_speed` | Keystroke Dynamics | **0.4539** | char/s | YES | Available |
| `backspace_rate` | Keystroke Dynamics | **0.0000** | ratio | Diagnostic | Available |
| `paste_rate` | Keystroke Dynamics | **0.0000** | ratio | Diagnostic | Available |
| `scroll_event_count` | Scroll Patterns | **2.0000** | scrolls | YES | Available |
| `total_scroll_distance` | Scroll Patterns | **622.0000** | px | YES | Available |
| `mean_scroll_velocity` | Scroll Patterns | **1583.6000** | px/ms | YES | Available |
| `std_scroll_velocity` | Scroll Patterns | **1526.4000** | px/ms | YES | Available |
| `max_scroll_velocity` | Scroll Patterns | **3110.0000** | px/ms | YES | Available |
| `upward_scroll_ratio` | Scroll Patterns | **0.5000** | ratio | YES | Available |
| `downward_scroll_ratio` | Scroll Patterns | **0.5000** | ratio | YES | Available |
| `scroll_direction_change_count` | Scroll Patterns | **1.0000** | changes | YES | Available |
| `mean_scroll_interval_ms` | Scroll Patterns | **5434.0000** | ms | YES | Available |
| `scroll_burst_count` | Scroll Patterns | **2.0000** | bursts | YES | Available |
| `navigation_count` | Navigation & Routing | **1.0000** | routes | YES | Available |
| `unique_route_count` | Navigation & Routing | **1.0000** | unique | YES | Available |
| `mean_page_dwell_ms` | Navigation & Routing | **0.0000** | ms | YES | Available |
| `std_page_dwell_ms` | Navigation & Routing | **0.0000** | ms | YES | Available |
| `min_page_dwell_ms` | Navigation & Routing | **0.0000** | ms | YES | Available |
| `max_page_dwell_ms` | Navigation & Routing | **0.0000** | ms | YES | Available |
| `navigation_rate` | Navigation & Routing | **0.0648** | routes/min | YES | Available |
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
| `session_duration_ms` | Cross-Channel Ratios | **15423.0000** | ms | Diagnostic | Available |
| `total_behavior_event_count` | Cross-Channel Ratios | **53.0000** | events | YES | Available |
| `events_per_second` | Cross-Channel Ratios | **3.4364** | events/s | YES | Available |
| `active_behavior_duration_ms` | Cross-Channel Ratios | **14419.0000** | ms | Diagnostic | Available |
| `interaction_density` | Cross-Channel Ratios | **3.6757** | events/ms | Diagnostic | Available |
| `mouse_to_click_ratio` | Cross-Channel Ratios | **9.7500** | ratio | YES | Available |
| `click_to_navigation_ratio` | Cross-Channel Ratios | **4.0000** | ratio | YES | Available |
| `navigation_to_session_ratio` | Cross-Channel Ratios | **3.8903** | ratio | YES | Available |

---

*Confidential Security Report — Generated by CrossTrace Behavioral Integrity Verification System.*