# Phase 1 Feature Extraction Specification (Version 2.1)

**Status:** Reconstructed Review Draft — N_min thresholds approved; annotation mapping audit pending  
**Dataset Scope:** `web_bot_detection_dataset/phase1/` only (Phase 2 strictly excluded and quarantined)  
**Document Nature:** Specification-only documentation for CrossTrace. No extraction code, dataset files, model artifacts, configuration files, tests, or existing experiment results are modified by this document.

---

## 1. Purpose and Scope

This document defines the reconstructed Phase 1 feature extraction specification for the CrossTrace project, incorporating the Version 2.1 decisions.

It specifies:
- Dataset topology, deduplication rules, and train/test partition schemas.
- Raw input source fields, token parsing rules, and structural alignment invariants.
- The 11 approved primary candidate behavioral features, their mathematical formulas, and units.
- The approved $N_{\min}$ minimum valid observation thresholds and missing-value (`NaN`) semantics.
- Conservative outlier, jump-threshold ($D_{\text{jump}}$), timestamp-quality, and navigation-indicator rules.
- Strict training-only leakage prevention, imputation, and scaling pipelines.
- Target definitions for primary Binary (`HUMAN` vs `BOT`) and secondary Three-Class (`HUMAN` vs `MODERATE_BOT` vs `ADVANCED_BOT`) evaluations.
- Architectural boundary requirements ensuring isolation from CrossTrace's live SDK and Experiment A/B services.

This specification establishes feature definitions and computation rules; it does not claim that any feature separates humans from bots. Empirical utility must be determined through training-only cross-validation and evaluated once on the untouched test partition.

---

## 2. Dataset Topology and Partition Schema

### 2.1 Session Population and Deduplication
Phase 1 contains a total of **150 unique browsing sessions**:
- 50 `HUMAN` sessions
- 50 `moderate_bot` sessions
- 50 `advanced_bot` sessions

In the source dataset, the 50 human sessions are shared between the moderate and advanced annotation tracks:
- Track A: `humans_and_advanced_bots` (50 Human + 50 Advanced Bot)
- Track B: `humans_and_moderate_bots` (50 Human + 50 Moderate Bot)

**Deduplication Rule:** When assembling the unified Phase 1 dataset, the 50 human sessions must be deduplicated by their unique `session_id` and included **exactly once**. Never concatenate Track A and Track B naively, which would duplicate human sessions.

### 2.2 Canonical Partition Counts
Original benchmark train/test assignments must be strictly preserved:

| Class | Train Sessions | Test Sessions | Total Unique Sessions |
| :--- | :---: | :---: | :---: |
| `HUMAN` | 35 | 15 | 50 |
| `moderate_bot` | 35 | 15 | 50 |
| `advanced_bot` | 35 | 15 | 50 |
| **Total** | **105** | **45** | **150** |

All feature selection, threshold estimation ($D_{\text{jump}}$), imputation, and scaling parameters must be learned exclusively on the 105 training sessions. The 45 test sessions remain quarantined until final, one-time model evaluation.

---

## 3. Raw Input Fields and Parsing Contract

### 3.1 Raw Telemetry Fields
Each Phase 1 session folder contains `mouse_movements.json` with the following schema:

| Field Name | Type | Content / Format | Validation Rule |
| :--- | :--- | :--- | :--- |
| `session_id` | String | 26-character alphanumeric string (`[a-z0-9]{26}`) | Must match directory name and annotation split record. Metadata only; never passed as a model feature. |
| `total_behaviour` | String | Interleaved event token stream: `[token][token]...` | Must contain valid tokens: movement `m(x,y)`, left click `c(l)`, right click `c(r)`, middle click `c(m)`, scroll `s(v)`. |
| `mousemove_times` | String | Comma-separated integer timestamps: `t0,t1,...,tn-1` | Must parse to $N$ non-negative 64-bit integers. Corresponding to movement events only. |
| `mousemove_total_behaviour` | String | Concatenated coordinate pairs: `[x0,y0][x1,y1]...` | Must parse to $N$ integer coordinate tuples $(x_i, y_i)$. |

### 3.2 Structural Alignment Invariant
For every session, the movement array lengths must satisfy:
$$N_{\text{coords}} \equiv N_{\text{times}} \equiv N_{\text{move\_tokens}}$$

- If any array count differs, the record fails structural integrity.
- It must be flagged as `CORRUPT_ALIGNMENT` and excluded from feature extraction.
- **Strict Rule:** Never truncate arrays to force matching lengths. Never fabricate or interpolate missing timestamps or coordinates.
- Parsing status and valid observation counts must be preserved as session-level quality diagnostics.

---

## 4. Approved 11 Primary Candidate Behavioral Features

The primary feature set consists of **11 scale-free behavioral features** capturing event intensity, trajectory geometry, temporal regularity, hesitation frequency, and movement dynamics.

### 4.1 Feature Mathematical Definitions

Let $N$ be the number of movement events. There are $N-1$ transitions.  
For transition $i \in \{0, \dots, N-2\}$:
- Displacements: $\Delta x_i = x_{i+1} - x_i, \quad \Delta y_i = y_{i+1} - y_i$
- Step Euclidean distance: $d_i = \sqrt{(\Delta x_i)^2 + (\Delta y_i)^2}$
- Inter-event interval: $\Delta t_i = t_{i+1} - t_i$

#### Valid Index Sets:
- **Positive Timing Interval Set:** $\mathcal{I}_{\Delta t}^+ = \{i \mid \Delta t_i > 0\}$
- **Positive Bounded Step Distance Set:** $\mathcal{I}_d^+ = \{i \mid 0 < d_i \le D_{\text{jump}}\}$, where $D_{\text{jump}}$ is the frozen training jump threshold.
- **Eligible Speed Step Set:** $\mathcal{I}_v = \mathcal{I}_{\Delta t}^+ \cap \mathcal{I}_d^+ = \{i \mid \Delta t_i > 0 \land 0 < d_i \le D_{\text{jump}}\}$
- **Valid Direction Pair Set:** A direction angle $\theta_i = \text{atan2}(\Delta y_i, \Delta x_i)$ is defined only when $d_i \in \mathcal{I}_d^+$. A valid direction transition requires adjacent displacement steps in the original sequence without bridging over zero-distance steps, extreme jumps, or invalid time intervals:
  $$\mathcal{I}_{\text{turn}} = \{i \mid i \in \mathcal{I}_d^+ \land (i+1) \in \mathcal{I}_d^+ \land i \in \mathcal{I}_{\Delta t}^+ \land (i+1) \in \mathcal{I}_{\Delta t}^+\}$$
  Angular difference: $\Delta \theta_i = |((\theta_{i+1} - \theta_i + \pi) \bmod 2\pi) - \pi| \in [0, \pi]$.

---

### 4.2 Primary Feature Formulas and Descriptions

1. **`clicks_per_1000_moves`** [Rate per 1,000 movements]:
   $$\text{clicks\_per\_1000\_moves} = 1000 \times \frac{N_{\text{clicks}}}{N_{\text{moves}}}$$
   Where $N_{\text{clicks}} = \text{count}(c(l)) + \text{count}(c(r)) + \text{count}(c(m))$ in `total_behaviour`. Measures click interaction density normalized by cursor activity.

2. **`scrolls_per_1000_moves`** [Rate per 1,000 movements]:
   $$\text{scrolls\_per\_1000\_moves} = 1000 \times \frac{N_{\text{scrolls}}}{N_{\text{moves}}}$$
   Where $N_{\text{scrolls}} = \sum \mathbb{I}(\text{token starts with } \texttt{"s("})$. Measures page-reading and wheel activity normalized by cursor activity.

3. **`step_dist_median`** [Pixels]:
   $$\text{step\_dist\_median} = \text{Median}\left(\{d_i \mid i \in \mathcal{I}_d^+\}\right)$$
   Median step distance across positive bounded displacements. Detects discrete, quantized step increments characteristic of automated trajectory generators.

4. **`step_dist_iqr`** [Pixels]:
   $$\text{step\_dist\_iqr} = P_{75}\left(\{d_i \mid i \in \mathcal{I}_d^+\}\right) - P_{25}\left(\{d_i \mid i \in \mathcal{I}_d^+\}\right)$$
   Interquartile range of positive bounded step displacements, measuring spatial movement variability.

5. **`dir_change_45_per_1000_pairs`** [Rate per 1,000 direction pairs]:
   $$\text{dir\_change\_45\_per\_1000\_pairs} = 1000 \times \frac{\sum_{i \in \mathcal{I}_{\text{turn}}} \mathbb{I}(\Delta \theta_i > \pi/4)}{|\mathcal{I}_{\text{turn}}|}$$
   Rate of trajectory deflections exceeding $45^\circ$, capturing neuromuscular micro-corrections and path curvature.

6. **`iei_median`** [Milliseconds]:
   $$\text{iei\_median} = \text{Median}\left(\{\Delta t_i \mid i \in \mathcal{I}_{\Delta t}^+\}\right)$$
   Median inter-event interval across positive time deltas (~16.7 ms for standard 60 Hz display refresh cycles).

7. **`iei_p95`** [Milliseconds]:
   $$\text{iei\_p95} = P_{95}\left(\{\Delta t_i \mid i \in \mathcal{I}_{\Delta t}^+\}\right)$$
   95th percentile of positive inter-event intervals, quantifying temporal dispatch jitter versus rigid timer loops.

8. **`iei_cv`** [Ratio]:
   $$\text{iei\_cv} = \frac{\sigma\left(\{\Delta t_i \mid i \in \mathcal{I}_{\Delta t}^+\}\right)}{\mu\left(\{\Delta t_i \mid i \in \mathcal{I}_{\Delta t}^+\}\right)}$$
   Coefficient of variation of positive inter-event intervals (standard deviation divided by arithmetic mean). Measures pacing irregularity.

9. **`pauses_250_per_1000_intervals`** [Rate per 1,000 positive intervals]:
   $$\text{pauses\_250_per\_1000\_intervals} = 1000 \times \frac{\sum_{i \in \mathcal{I}_{\Delta t}^+} \mathbb{I}(\Delta t_i \ge 250\text{ ms})}{|\mathcal{I}_{\Delta t}^+|}$$
   Normalized frequency of cognitive and visual processing pauses ($\ge 250\text{ ms}$) per 1,000 valid positive intervals.

10. **`speed_median`** [Pixels per second]:
    $$\text{speed\_median} = \text{Median}\left(\left\{\frac{d_i}{\Delta t_i / 1000.0} \;\middle|\; i \in \mathcal{I}_v\right\}\right)$$
    Median cursor velocity across positive bounded displacements with valid positive intervals.

11. **`speed_p95`** [Pixels per second]:
    $$\text{speed\_p95} = P_{95}\left(\left\{\frac{d_i}{\Delta t_i / 1000.0} \;\middle|\; i \in \mathcal{I}_v\right\}\right)$$
    95th percentile cursor velocity across eligible speed observations, reflecting ballistic sweep velocities.

---

## 5. Approved $N_{\min}$ Thresholds and Missing-Value Semantics

### 5.1 Approved $N_{\min}$ Table

| Feature Name | Required Observation Series | Minimum Valid Observations ($N_{\min}$) | Rationale / Computation Condition |
| :--- | :--- | :---: | :--- |
| `clicks_per_1000_moves` | Valid movement events ($N_{\text{moves}}$) | **1** | Requires at least 1 move in denominator. |
| `scrolls_per_1000_moves` | Valid movement events ($N_{\text{moves}}$) | **1** | Requires at least 1 move in denominator. |
| `step_dist_median` | Positive bounded distances ($\mathcal{I}_d^+$) | **10** | Minimum sample size for non-degenerate median. |
| `step_dist_iqr` | Positive bounded distances ($\mathcal{I}_d^+$) | **10** | Minimum sample size for 25th/75th percentiles. |
| `dir_change_45_per_1000_pairs` | Valid direction pairs ($\mathcal{I}_{\text{turn}}$) | **10** | Requires at least 10 direction pairs in denominator. |
| `iei_median` | Positive intervals ($\mathcal{I}_{\Delta t}^+$) | **10** | Minimum sample size for timing median. |
| `iei_p95` | Positive intervals ($\mathcal{I}_{\Delta t}^+$) | **100** | Extreme 95th percentile requires at least 100 samples. |
| `iei_cv` | Positive intervals ($\mathcal{I}_{\Delta t}^+$) | **10** | Requires at least 10 samples for sample standard deviation. |
| `pauses_250_per_1000_intervals` | Positive intervals ($\mathcal{I}_{\Delta t}^+$) | **10** | Requires at least 10 intervals in denominator. |
| `speed_median` | Eligible speed steps ($\mathcal{I}_v$) | **10** | Minimum sample size for velocity median. |
| `speed_p95` | Eligible speed steps ($\mathcal{I}_v$) | **100** | Extreme 95th percentile velocity requires at least 100 samples. |

### 5.2 Missing-Value and Availability Semantics
- **Computability vs Stability:** These thresholds represent strict computability gates. If valid observations $< N_{\min}$, the feature value is emitted as `NaN` / `UNAVAILABLE`.
- **Never Default to Zero:** An unavailable feature must **never** be replaced with `0.0`.
- **Legitimate Zero Values:** If the denominator meets or exceeds $N_{\min}$ and the numerator event count is zero (e.g. 0 scrolls across 500 movements), the feature evaluates to `0.0`. This is a valid, informative physical measurement.
- **Session Retention:** A session is never discarded merely because one or more features evaluate to `NaN`. Missingness is handled downstream through the approved training-fitted imputer pipeline.
- **Observation Diagnostics:** The extraction engine must record the actual observation count and availability status for every feature as session metadata.

---

## 6. Outlier Policy and Jump Threshold ($D_{\text{jump}}$)

### 6.1 Telemetry Discontinuities
In Phase 1, `mouse_movements.json` does not provide page-URL boundaries. When an operator clicks a navigation link, several seconds may elapse before the next page renders, causing the cursor to resume at a distant coordinate.

### 6.2 Jump Threshold Definition
- $D_{\text{jump}}$ is defined as the **99.5th percentile of positive step distances across the training fold only**:
  $$D_{\text{jump}} = P_{99.5}\left(\{d_i \mid d_i > 0, \text{ session } \in \text{Train}\}\right)$$
- **Leakage Prevention:** $D_{\text{jump}}$ must be computed strictly on the training partition. It is frozen and applied to validation/test folds without re-estimation.
- **Exclusion Scope:** Steps exceeding $D_{\text{jump}}$ are excluded from positive bounded distance sets ($\mathcal{I}_d^+$) and speed sets ($\mathcal{I}_v$). They are never deleted from raw sequences and are recorded in `extreme_jump_count`.

---

## 7. Quality Diagnostics and Excluded Modalities

### 7.1 Diagnostic Quality Metrics (Ablation Only)
The following metrics describe collection-system behavior, instrumentation anomalies, or unconfirmed boundary cues. They are retained as audit diagnostics and **excluded** from the primary 11-feature behavioral model:
1. `duplicate_dt_count`: Count of transitions where $\Delta t_i == 0$.
2. `negative_dt_count`: Count of transitions where $\Delta t_i < 0$.
3. `has_negative_interval`: Boolean quality flag ($1$ if any $\Delta t_i < 0$, else $0$).
4. `zero_dist_count`: Count of transitions where $d_i == 0$.
5. `zero_dist_ratio`: $\text{zero\_dist\_count} / (N-1)$ when $N-1 \ge 10$.
6. `extreme_jump_count`: Count of transitions where $d_i > D_{\text{jump}}$.
7. `unconfirmed_click_pause_indicator_count`: Count of occurrences where a click token in `total_behaviour` is situated between two movement events separated by $\Delta t \ge 2,000\text{ ms}$. This is an approximate navigation proxy, not proof of an HTTP page load.
8. `wall_clock_span_ms`: $t_{N-1} - t_0$ (sensitive to system clock jumps).
9. `positive_interval_sum_ms`: $\sum_{i \in \mathcal{I}_{\Delta t}^+} \Delta t_i$ (cumulative positive interval time; not physical movement time).

### 7.2 Hard Excluded Modalities
The following features are strictly excluded from the primary model:
- **Numerical Acceleration ($\text{px/s}^2$):** Excluded because discrete pixel coordinates and ~16 ms sampling intervals produce extreme second-derivative quantization noise ($\pm 10^6\text{ px/s}^2$).
- **Click Press Duration:** Unavailable in Phase 1 (no `mousedown`/`mouseup` timestamps).
- **Absolute Time-of-Day:** Excluded as Phase 1 timestamps represent arbitrary hardware offsets (`343852821`), not synchronized epoch dates.
- **Raw / Bounded Straightness:** Excluded from the primary 11-feature set due to multi-page navigation boundary distortion.
- **Keyboard Dynamics:** Unavailable in Phase 1 telemetry.

---

## 8. Training-Only Preprocessing and Leakage Prevention

```
Phase 1 Telemetry Data (105 Train / 45 Test)
       │
       ▼
[Cross-Validation Training Fold Only]
       │
       ├── 1. Compute D_jump = P99.5(train step distances)
       │
       ├── 2. Extract 11 candidate features (emit NaN if N < N_min)
       │
       ├── 3. Fit SimpleImputer(strategy='median') on Training Features
       │
       ├── 4. Fit StandardScaler() or RobustScaler() on Training Features
       │
       └── 5. Freeze D_jump, Imputer, and Scaler Parameters
       │
       ▼
[Validation Fold / Quarantined Test Split]
       │
       ├── Apply Frozen D_jump to extract bounded features
       ├── Apply Frozen Imputer (no refitting)
       └── Apply Frozen Scaler (no refitting)
```

1. **Partition Isolation:** The 45 test sessions must remain quarantined. Test distributions must never influence $D_{\text{jump}}$, feature selection, imputation values, or scaling parameters.
2. **Imputation Policy:** Missing values (`NaN`) in continuous features must be imputed using the training-fold median (`SimpleImputer(strategy='median')`). Missingness indicators may be added only when training-fold missingness is present and informative.
3. **Final Evaluation Protocol:** Preprocessing transformations must be fit once across all 105 training sessions, frozen, and evaluated once on the 45 test sessions.

---

## 9. Evaluation Protocols and Performance Metrics

### 9.1 Primary Evaluation: Binary Classification (`HUMAN` vs `BOT`)
- **Target Schema:** $0 = \text{HUMAN}$, $1 = \text{BOT}$ (combining `moderate_bot` and `advanced_bot`).
- **Partition Alignment:**
  - Training: 35 Human vs 70 Bot (105 sessions total; 1 : 2 ratio).
  - Test: 15 Human vs 30 Bot (45 sessions total; 1 : 2 ratio).
- **Mandatory Reporting Metrics:** Balanced Accuracy, Macro-F1, Precision, Recall, Human False Positive Rate (FPR), Bot False Negative Rate (FNR), and Confusion Matrix. Standard accuracy alone is insufficient due to class imbalance.

### 9.2 Secondary Evaluation: Three-Class Classification
- **Target Schema:** $0 = \text{HUMAN}$, $1 = \text{MODERATE\_BOT}$, $2 = \text{ADVANCED\_BOT}$.
- **Partition Alignment:**
  - Training: 35 Human, 35 Moderate Bot, 35 Advanced Bot (105 sessions total; perfectly balanced 1:1:1).
  - Test: 15 Human, 15 Moderate Bot, 15 Advanced Bot (45 sessions total; perfectly balanced 1:1:1).
- **Mandatory Reporting Metrics:** Macro-F1, Balanced Accuracy, Per-Class Precision/Recall, and 3x3 Confusion Matrix.

### 9.3 Reporting Integrity
- Training, cross-validation, and test results must be reported in distinct, explicitly labeled tables.
- Raw model outputs must not be described as calibrated probabilities.
- High performance on Phase 1 must not be claimed as generalized bot detection without independent multi-environment verification.

---

## 10. Architectural Boundary Requirements

To preserve CrossTrace system stability:
1. **Dedicated Module:** Phase 1 feature extraction must be implemented in a dedicated module (e.g. `ml/features/phase1_extractor.py`).
2. **Zero Modification to Live Stack:**
   - Do **not** modify or overload `ml/features/extractor.py` (which powers the CrossTrace Browser SDK and live 76-feature pipeline).
   - Do **not** modify `backend/app/services/feature_engineering.py` or `ml/features/pipeline.py`.
   - Do **not** alter existing Experiment A (64-feature XGBoost) or Experiment B (12-feature Kinematic) artifacts, configs, manifests, or tests.
3. **No Changes to Existing Datasets:** Do not alter `ml/data/features.csv`, `ml/data/metadata.csv`, or protected baseline hashes.

---

## 11. Verification and Implementation Checklist

Before implementation proceeds:
- [x] Document labeled as **Reconstructed Review Draft — N_min thresholds approved; annotation mapping audit pending**.
- [x] File placed at exact path: `docs/phase1-feature-extraction-v2.1.md`.
- [x] Phase 2 strictly quarantined and excluded.
- [x] All 11 approved feature names and mathematical definitions specified.
- [x] All 11 numeric $N_{\min}$ thresholds explicitly defined in Section 5.1.
- [x] Dual-task evaluation plans (105 train / 45 test) defined without session duplication.
- [x] Documentation-only contract maintained (zero source code, models, or datasets modified).
