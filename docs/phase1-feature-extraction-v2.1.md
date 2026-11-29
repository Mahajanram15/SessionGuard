# Phase 1 Feature Extraction Specification (Version 2.1)

**Status:** Finalized and Frozen — Cross-Validation Strategy Codified; Observation Adequacy Verified  
**Dataset Scope:** `web_bot_detection_dataset/phase1/` only (Phase 2 strictly excluded and quarantined)  
**Document Nature:** Finalized and frozen engineering specification for CrossTrace. No extraction code, dataset files, model artifacts, configuration files, tests, or existing experiment results are modified by this document.

---

## 1. Purpose and Scope

This document finalizes and freezes the Phase 1 feature extraction specification for the CrossTrace project, incorporating all approved Version 2.1 decisions and empirical dataset audit results.

It specifies:
- Verified dataset topology, deduplication invariants, and train/test partition schemas.
- Raw input source fields, token parsing rules, and structural alignment invariants ($N_{\text{coords}} \equiv N_{\text{times}} \equiv N_{\text{move\_tokens}}$).
- The 11 approved primary candidate behavioral features, their mathematical formulas, units, and extraction contracts.
- Approved $N_{\min}$ observation thresholds, verified feature-level observation adequacy results, and missing-value (`NaN`) semantics.
- Outlier policy, jump threshold definition, and verified benchmark value ($D_{\text{jump}} = 79.0063\text{ px}$).
- A deterministic 5-fold stratified cross-validation protocol (`StratifiedKFold`, `seed=42`) with strict zero-leakage fold-level thresholding and documented participant-grouping limitations.
- Target schemas and evaluation protocols for primary Binary (`HUMAN` vs `BOT`) and secondary Three-Class (`HUMAN` vs `MODERATE_BOT` vs `ADVANCED_BOT`) evaluations.
- Architectural boundary requirements ensuring complete isolation from CrossTrace's live SDK and Experiment A/B baselines.

This specification establishes feature definitions and computation rules; it does not claim that any feature separates humans from bots. Empirical utility must be determined through training-only cross-validation and evaluated once on the untouched test partition.

---

## 2. Dataset Topology and Partition Schema

### 2.1 Session Population and Deduplication
Phase 1 contains a total of **150 unique browsing sessions**:
- 50 `HUMAN` sessions
- 50 `moderate_bot` sessions
- 50 `advanced_bot` sessions

In the source dataset, the 50 human sessions are distributed across two annotation tracks:
- Track A: `humans_and_advanced_bots` (50 Human + 50 Advanced Bot)
- Track B: `humans_and_moderate_bots` (50 Human + 50 Moderate Bot)

**Deduplication Rule (Empirically Verified):**
- Read-only audit confirmed that the 50 human sessions in Track A and Track B share identical 26-character `session_id` identifiers, identical partition assignments (35 train / 15 test in both tracks), and byte-for-byte identical raw `mouse_movements.json` files.
- When assembling the unified Phase 1 dataset, the 50 human sessions must be deduplicated by their unique `session_id` and included **exactly once**. Never concatenate Track A and Track B naively, which would duplicate human sessions.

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

- Audit finding: Verified across all 150 sessions (1,103,181 total movement events) with **zero failures**.
- If any array count differs in future data, the record fails structural integrity, must be flagged as `CORRUPT_ALIGNMENT`, and excluded from feature extraction.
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
   $$\text{pauses\_250\_per\_1000\_intervals} = 1000 \times \frac{\sum_{i \in \mathcal{I}_{\Delta t}^+} \mathbb{I}(\Delta t_i \ge 250\text{ ms})}{|\mathcal{I}_{\Delta t}^+|}$$
   Normalized frequency of cognitive and visual processing pauses ($\ge 250\text{ ms}$) per 1,000 valid positive intervals.

10. **`speed_median`** [Pixels per second]:
    $$\text{speed\_median} = \text{Median}\left(\left\{\frac{d_i}{\Delta t_i / 1000.0} \;\middle|\; i \in \mathcal{I}_v\right\}\right)$$
    Median cursor velocity across positive bounded displacements with valid positive intervals.

11. **`speed_p95`** [Pixels per second]:
    $$\text{speed\_p95} = P_{95}\left(\left\{\frac{d_i}{\Delta t_i / 1000.0} \;\middle|\; i \in \mathcal{I}_v\right\}\right)$$
    95th percentile cursor velocity across eligible speed observations, reflecting ballistic sweep velocities.

---

## 5. Approved $N_{\min}$ Thresholds and Observation Adequacy

### 5.1 Approved $N_{\min}$ Table and Empirical Adequacy Results
All thresholds are preserved as approved. The table records the actual empirical eligible observation ranges across all 150 canonical sessions:

| Feature Name | Denominator Observation Series | $N_{\min}$ | Min Eligible Count | Median Eligible Count | Max Eligible Count | Sessions Meeting $N_{\min}$ | Sessions Failing $N_{\min}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `clicks_per_1000_moves` | Valid movement events ($N_{\text{moves}}$) | **1** | 1,412 | 6,800.0 | 17,761 | **150 / 150** | **0** |
| `scrolls_per_1000_moves` | Valid movement events ($N_{\text{moves}}$) | **1** | 1,412 | 6,800.0 | 17,761 | **150 / 150** | **0** |
| `step_dist_median` | Positive bounded distances ($|\mathcal{I}_d^+|$) | **10** | 1,399 | 6,750.5 | 17,562 | **150 / 150** | **0** |
| `step_dist_iqr` | Positive bounded distances ($|\mathcal{I}_d^+|$) | **10** | 1,399 | 6,750.5 | 17,562 | **150 / 150** | **0** |
| `dir_change_45_per_1000_pairs` | Valid direction pairs ($|\mathcal{I}_{\text{turn}}|$) | **10** | 1,390 | 6,726.0 | 17,493 | **150 / 150** | **0** |
| `iei_median` | Positive intervals ($|\mathcal{I}_{\Delta t}^+|$) | **10** | 1,411 | 6,799.0 | 17,760 | **150 / 150** | **0** |
| `iei_p95` | Positive intervals ($|\mathcal{I}_{\Delta t}^+|$) | **100** | 1,411 | 6,799.0 | 17,760 | **150 / 150** | **0** |
| `iei_cv` | Positive intervals ($|\mathcal{I}_{\Delta t}^+|$) | **10** | 1,411 | 6,799.0 | 17,760 | **150 / 150** | **0** |
| `pauses_250_per_1000_intervals` | Positive intervals ($|\mathcal{I}_{\Delta t}^+|$) | **10** | 1,411 | 6,799.0 | 17,760 | **150 / 150** | **0** |
| `speed_median` | Eligible speed steps ($|\mathcal{I}_v|$) | **10** | 1,399 | 6,750.5 | 17,562 | **150 / 150** | **0** |
| `speed_p95` | Eligible speed steps ($|\mathcal{I}_v|$) | **100** | 1,399 | 6,750.5 | 17,562 | **150 / 150** | **0** |

### 5.2 Missing-Value and Availability Semantics
- **Computability Gating:** If valid observations $< N_{\min}$, the feature value is emitted as `NaN` / `UNAVAILABLE`.
- **Never Default to Zero:** An unavailable feature must **never** be replaced with `0.0`.
- **Legitimate Numeric Zeros:** If the denominator meets or exceeds $N_{\min}$ and the numerator event count is zero (e.g. 0 scrolls across 1,412+ movements in bot sessions), the feature evaluates to a valid numeric `0.0`. This reflects legitimate behavioral absence, not uncomputability.
- **Session Retention:** Zero sessions were discarded. All 150 canonical sessions meet all 11 $N_{\min}$ thresholds and are retained in full.
- **Observation Diagnostics:** The extraction engine must record actual observation counts ($N_{\text{moves}}$, $|\mathcal{I}_{\Delta t}^+|$, $|\mathcal{I}_d^+|$, $|\mathcal{I}_{\text{turn}}|$, $|\mathcal{I}_v|$) as session metadata.

---

## 6. Outlier Policy and Jump Threshold ($D_{\text{jump}}$)

### 6.1 Telemetry Discontinuities
In Phase 1, `mouse_movements.json` does not provide page-URL boundaries. When an operator clicks a navigation link, several seconds may elapse before the next page renders, causing the cursor to resume at a distant coordinate.

### 6.2 Jump Threshold Definition & Verified Parameter
- $D_{\text{jump}}$ is defined as the **99.5th percentile of positive step distances across the training partition only**:
  $$D_{\text{jump}} = P_{99.5}\left(\{d_i \mid d_i > 0, \text{ session } \in \text{Train}\}\right)$$
- **Leakage Prevention:** $D_{\text{jump}}$ must be computed strictly on the training partition. It is frozen and applied to validation/test partitions without re-estimation.
- **Verified Benchmark Calculation:**
  - **Input Observation Pool:** Exactly 754,979 positive step distance observations across the 105 canonical training sessions.
  - **Calculation Method:** `numpy.percentile(..., 99.5, method='linear')`.
  - **Frozen Threshold Value:**
    $$D_{\text{jump}} = \mathbf{79.006329\text{ px}} \quad (\text{rounds to } 79.0063\text{ px})$$
  - **Application:** Applied unchanged to the 45 quarantined test sessions.
- **Exclusion Scope:** Steps exceeding $D_{\text{jump}}$ are excluded from positive bounded distance sets ($\mathcal{I}_d^+$) and speed sets ($\mathcal{I}_v$). They are never deleted from raw sequences and are recorded in `extreme_jump_count`.

---

## 7. Quality Diagnostics and Excluded Modalities

### 7.1 Diagnostic Quality Metrics (Ablation Only)
Retained as audit diagnostics and **excluded** from the primary 11-feature behavioral model:
1. `duplicate_dt_count`: Count of transitions where $\Delta t_i == 0$. (Verified: observed in 2 human train sessions).
2. `negative_dt_count`: Count of transitions where $\Delta t_i < 0$. (Verified: observed in 1 human test session, 1 transition).
3. `has_negative_interval`: Boolean quality flag ($1$ if any $\Delta t_i < 0$, else $0$).
4. `zero_dist_count`: Count of transitions where $d_i == 0$.
5. `zero_dist_ratio`: $\text{zero\_dist\_count} / (N-1)$ when $N-1 \ge 10$.
6. `extreme_jump_count`: Count of transitions where $d_i > D_{\text{jump}}$.
7. `unconfirmed_click_pause_indicator_count`: Count of occurrences where a click token in `total_behaviour` is situated between two movement events separated by $\Delta t \ge 2,000\text{ ms}$.
8. `wall_clock_span_ms`: $t_{N-1} - t_0$.
9. `positive_interval_sum_ms`: $\sum_{i \in \mathcal{I}_{\Delta t}^+} \Delta t_i$.

### 7.2 Hard Excluded Modalities
The following features are strictly excluded from the primary model:
- **Numerical Acceleration ($\text{px/s}^2$):** Excluded due to extreme second-derivative quantization noise ($\pm 10^6\text{ px/s}^2$).
- **Click Press Duration:** Unavailable in Phase 1 (no `mousedown`/`mouseup` timestamps).
- **Absolute Time-of-Day:** Excluded as Phase 1 timestamps represent arbitrary hardware offsets (`343852821`), not synchronized epoch dates.
- **Raw / Bounded Straightness:** Excluded from the primary 11-feature set due to multi-page navigation boundary distortion.
- **Keyboard Dynamics:** Unavailable in Phase 1 telemetry.

---

## 8. Cross-Validation Protocol and Leakage Prevention

### 8.1 Codified Cross-Validation Strategy
Cross-validation is conducted strictly on the **105 canonical training sessions**:

```python
from sklearn.model_selection import StratifiedKFold

# Mandatory deterministic sorting before splitting:
canonical_train_sids = sorted(train_session_ids)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

#### Deterministic Partition Breakdown:
- **Number of Folds ($K$):** 5.
- **Random Seed:** `random_state = 42`.
- **Validation Fold Composition (per fold):** Exactly **21 sessions** (7 Human, 7 Moderate Bot, 7 Advanced Bot).
- **Training Partition Composition (per fold):** Exactly **84 sessions** (28 Human, 28 Moderate Bot, 28 Advanced Bot).
- **Class Balance:** Perfectly preserved at 1:1:1 (3-class) and 1:2 (binary) across all 5 folds.

### 8.2 Participant Grouping Audit Finding and External Validity Limitation
- **Grouping Audit Finding:** Read-only inspection of annotations, raw JSON files, and 96,365 lines of web logs confirmed that participant identifiers, IP addresses, and user IDs are 100% absent or scrubbed (`-`). Every session is an unlinked, opaque session ID.
- **Methodological Limitation:** Because participant-level grouping is physically impossible, session-level `StratifiedKFold` is the only viable cross-validation method. If multiple sessions were generated by the same human participant or bot script configuration, intra-operator behavioral similarities could cross between fold training and validation sets. This limitation must be explicitly documented in all research outputs.

### 8.3 Zero-Leakage Fold Processing Pipeline

```
105 Canonical Training Sessions
       │
       ├── StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
       │
       ▼
[For Each Fold k in 1..5]
       │
       ├── 1. Train Partition (84 sessions: 28H / 28M / 28A)
       │      ├── Compute fold threshold D_jump^(k) = P99.5(train step distances)
       │      ├── Extract 11 candidate features (emit NaN if count < N_min)
       │      ├── Fit SimpleImputer(strategy='median') on Fold Training Features
       │      └── Fit StandardScaler() or RobustScaler() on Fold Training Features
       │
       ▼
[Validation Partition k (21 sessions: 7H / 7M / 7A)]
       │
       ├── Apply Frozen D_jump^(k) (no recomputation)
       ├── Apply Frozen Imputer (no refitting)
       └── Apply Frozen Scaler (no refitting)
```

- **Fold $D_{\text{jump}}^{(k)}$ Verification:** In empirical simulation, fold-specific thresholds were computed strictly on each fold's ~600,000 training observations (Fold 1: 78.00 px, Fold 2: 81.00 px, Fold 3: 79.00 px, Fold 4: 79.00 px, Fold 5: 80.06 px; mean = 79.41 px, std = 1.04 px), demonstrating strong parametric stability without validation contamination.

---

## 9. Evaluation Protocols and Performance Metrics

### 9.1 Primary Evaluation: Binary Classification (`HUMAN` vs `BOT`)
- **Target Schema:** $0 = \text{HUMAN}$, $1 = \text{BOT}$ (combining `moderate_bot` and `advanced_bot`).
- **Partition Alignment:**
  - Training: 35 Human vs 70 Bot (105 sessions total; 1 : 2 ratio).
  - Test: 15 Human vs 30 Bot (45 sessions total; 1 : 2 ratio).
- **Mandatory Reporting Metrics:** Balanced Accuracy, Macro-F1, Precision, Recall, Human False Positive Rate (FPR), Bot False Negative Rate (FNR), and Confusion Matrix.

### 9.2 Secondary Evaluation: Three-Class Classification
- **Target Schema:** $0 = \text{HUMAN}$, $1 = \text{MODERATE\_BOT}$, $2 = \text{ADVANCED\_BOT}$.
- **Partition Alignment:**
  - Training: 35 Human, 35 Moderate Bot, 35 Advanced Bot (105 sessions total; 1:1:1 ratio).
  - Test: 15 Human, 15 Moderate Bot, 15 Advanced Bot (45 sessions total; 1:1:1 ratio).
- **Mandatory Reporting Metrics:** Macro-F1, Balanced Accuracy, Per-Class Precision/Recall, and 3x3 Confusion Matrix.

### 9.3 Reporting Integrity
- Cross-validation results and test partition results must be presented in separate, explicitly labeled tables.
- Raw model outputs must not be described as calibrated probabilities.
- Model accuracy, class separation, or generalization claims must never be asserted prior to actual model evaluation.

---

## 10. Architectural Boundary Requirements

To preserve CrossTrace system stability:
1. **Dedicated Module:** Phase 1 feature extraction must be implemented in an isolated module (`ml/features/phase1_extractor.py`).
2. **Zero Modification to Live Stack:**
   - Do **not** modify or overload `ml/features/extractor.py` (which powers the CrossTrace Browser SDK and live 76-feature pipeline).
   - Do **not** modify `backend/app/services/feature_engineering.py` or `ml/features/pipeline.py`.
   - Do **not** alter existing Experiment A (64-feature XGBoost) or Experiment B (12-feature Kinematic) artifacts, configs, manifests, or tests.
3. **No Changes to Existing Datasets:** Do not alter `ml/data/features.csv`, `ml/data/metadata.csv`, or protected baseline hashes.

---

## 11. Verification and Status Checklist

Specification status: **Finalized and Frozen**.

- [x] Status labeled as **Finalized and Frozen — Cross-Validation Strategy Codified; Observation Adequacy Verified**.
- [x] File placed at exact path: `docs/phase1-feature-extraction-v2.1.md`.
- [x] Phase 2 strictly quarantined and excluded.
- [x] 150 canonical sessions verified with deduplicated shared humans (35:15 split per class).
- [x] All 11 approved feature names and mathematical definitions preserved.
- [x] All 11 numeric $N_{\min}$ thresholds preserved and verified adequate (min eligible count $\ge 1,390$).
- [x] $D_{\text{jump}} = 79.006329\text{ px}$ verified on 754,979 training distance steps.
- [x] Stratified 5-Fold CV codified (`seed=42`, sorted session IDs, 28:7 per class per fold).
- [x] Absence of participant identifiers and resulting external-validity limitations documented.
- [x] Documentation-only contract maintained (zero source code, models, or datasets modified).
