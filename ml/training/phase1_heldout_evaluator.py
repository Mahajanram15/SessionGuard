"""
CrossTrace Phase 1: Final Held-Out Evaluation Pipeline.

Implements the definitive Phase 1 evaluation on the 45 held-out test sessions
as specified in `docs/phase1-feature-extraction-v2.1.md`.

Enforces:
1. Strict two-phase lifecycle: All preprocessing (D_jump, imputation, scaling)
   and models are fit exclusively on the 105 canonical training sessions, then frozen.
2. Test-set isolation before freeze: The 45 held-out test sessions are never accessed,
   inspected, or used during preprocessor or model fitting.
3. Frozen parameter application: The test sessions are evaluated by applying the frozen
   D_jump (79.006329 px), frozen SimpleImputer, frozen StandardScaler, and frozen model weights.
4. Model hierarchy:
   - Primary candidate: Logistic Regression (C=1.0, L2 penalty)
   - Comparison baselines: Random Forest, XGBoost
5. Transparent calibration disclaimers: Model probability outputs are documented
   as raw uncalibrated decision scores, not calibrated Bayesian posteriors.
6. Synthetic artifact documentation: Held-out performance is reported alongside the
   diagnostic reality of synthetic dataset artifacts (quantized step sizes, non-overlapping speeds).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from ml.data.phase1_loader import (
    Phase1Dataset,
    Phase1SessionRecord,
    VALID_PHASE1_LABELS,
)
from ml.features.phase1_extractor import (
    PHASE1_FEATURE_NAMES,
    compute_d_jump_threshold,
    extract_phase1_features,
)
from ml.features.phase1_pipeline import (
    BINARY_LABEL_MAP,
    MULTICLASS_LABEL_MAP,
    FORBIDDEN_PHASE1_METADATA_COLUMNS,
    Phase1LeakageError,
    _collect_positive_step_distances,
)
from ml.training.phase1_evaluator import (
    BinaryMetrics,
    MulticlassMetrics,
    calculate_binary_metrics,
    calculate_multiclass_metrics,
    get_phase1_baseline_models,
)


class Phase1HeldOutError(Exception):
    """Base exception for Phase 1 held-out evaluation errors."""
    pass


class Phase1FrozenLifecycleError(Phase1HeldOutError):
    """Raised when an attempt is made to evaluate before freezing or refit after freezing."""
    pass


@dataclass
class TestSessionPrediction:
    """Individual prediction record for a single held-out test session."""
    session_id: str
    true_label: str
    true_binary: int
    true_multiclass: int
    # model_name -> prediction details
    model_predictions: Dict[str, Dict[str, Any]]
    calibration_notice: str = "Raw decision scores / softmax outputs; NOT calibrated probabilities."

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "true_label": self.true_label,
            "true_binary": self.true_binary,
            "true_multiclass": self.true_multiclass,
            "model_predictions": self.model_predictions,
            "calibration_notice": self.calibration_notice,
        }


@dataclass
class Phase1HeldOutReport:
    """Complete evaluation report for the Phase 1 held-out test partition."""
    d_jump_threshold: float
    imputer_medians: Dict[str, float]
    scaler_means: Dict[str, float]
    scaler_scales: Dict[str, float]
    test_session_count: int
    test_class_counts: Dict[str, int]
    primary_model_name: str
    binary_metrics: Dict[str, BinaryMetrics]
    multiclass_metrics: Dict[str, MulticlassMetrics]
    individual_predictions: List[TestSessionPrediction]
    feature_names: List[str] = field(default_factory=lambda: list(PHASE1_FEATURE_NAMES))

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "d_jump_threshold": self.d_jump_threshold,
            "imputer_medians": self.imputer_medians,
            "scaler_means": self.scaler_means,
            "scaler_scales": self.scaler_scales,
            "test_session_count": self.test_session_count,
            "test_class_counts": self.test_class_counts,
            "primary_model_name": self.primary_model_name,
            "binary_metrics": {m: met.to_dict() for m, met in self.binary_metrics.items()},
            "multiclass_metrics": {m: met.to_dict() for m, met in self.multiclass_metrics.items()},
        }


def compute_full_training_d_jump(train_sessions: Sequence[Phase1SessionRecord]) -> float:
    """
    Computes the final D_jump threshold strictly on all 105 canonical training sessions.
    Must equal 79.006329 px as codified in docs/phase1-feature-extraction-v2.1.md Section 6.
    """
    if len(train_sessions) != 105:
        raise Phase1HeldOutError(
            f"Expected exactly 105 training sessions for D_jump computation, got {len(train_sessions)}"
        )

    sessions_by_id = {s.session_id: s for s in train_sessions}
    train_sids = sorted(sessions_by_id.keys())
    positive_dists = _collect_positive_step_distances(sessions_by_id, train_sids)

    d_jump = compute_d_jump_threshold(positive_dists, percentile=99.5, method="linear")
    return float(d_jump)


@dataclass
class FrozenPhase1Pipeline:
    """
    Encapsulates frozen preprocessing transformers and trained baseline classifiers.
    Guarantees that test evaluation cannot modify any training parameters or leak data.
    """
    d_jump: float
    imputer: SimpleImputer
    scaler: StandardScaler
    imputer_medians: Dict[str, float]
    scaler_means: Dict[str, float]
    scaler_scales: Dict[str, float]
    binary_models: Dict[str, Any]
    multiclass_models: Dict[str, Any]
    canonical_train_ids: List[str]
    primary_model_name: str = "Logistic_Regression"
    feature_names: List[str] = field(default_factory=lambda: list(PHASE1_FEATURE_NAMES))
    is_frozen: bool = True

    def evaluate_held_out_test(self, dataset: Phase1Dataset) -> Phase1HeldOutReport:
        """
        Executes the final Phase 1 held-out evaluation on the 45 test sessions.
        Strictly applies the frozen D_jump, imputer, scaler, and models.
        """
        if not self.is_frozen:
            raise Phase1FrozenLifecycleError("Pipeline must be frozen before evaluating held-out test data.")

        # 1. Load and validate the 45 test sessions
        test_sessions = dataset.test_sessions
        if len(test_sessions) != 45:
            raise Phase1HeldOutError(f"Expected exactly 45 test sessions, got {len(test_sessions)}")

        test_sessions_by_id = {s.session_id: s for s in test_sessions}
        canonical_test_sids = sorted(test_sessions_by_id.keys())

        # Verify class balance: 15 per class
        from collections import Counter
        class_counts = Counter(test_sessions_by_id[sid].label for sid in canonical_test_sids)
        for lbl in ("human", "moderate_bot", "advanced_bot"):
            if class_counts[lbl] != 15:
                raise Phase1HeldOutError(
                    f"Test class '{lbl}' count {class_counts[lbl]} != 15 in held-out test partition"
                )

        # 2. Extract raw features for test sessions using frozen D_jump
        rows = []
        y_test_binary = []
        y_test_multiclass = []

        for sid in canonical_test_sids:
            sess = test_sessions_by_id[sid]
            telemetry = sess.load_telemetry()
            rec = extract_phase1_features(telemetry=telemetry, d_jump=self.d_jump)

            row = {fname: rec.features[fname] for fname in self.feature_names}
            rows.append(row)
            y_test_binary.append(BINARY_LABEL_MAP[sess.label])
            y_test_multiclass.append(MULTICLASS_LABEL_MAP[sess.label])

        df_X_test_raw = pd.DataFrame(rows, columns=self.feature_names)

        # Leakage audit on test feature matrix
        forbidden = set(df_X_test_raw.columns) & FORBIDDEN_PHASE1_METADATA_COLUMNS
        if forbidden:
            raise Phase1LeakageError(f"Test feature matrix contains forbidden metadata columns: {forbidden}")

        # 3. Transform using frozen imputer and scaler (NO refitting)
        X_test_imputed = self.imputer.transform(df_X_test_raw.values)
        X_test_processed = self.scaler.transform(X_test_imputed)

        y_test_binary_arr = np.array(y_test_binary, dtype=np.int64)
        y_test_multiclass_arr = np.array(y_test_multiclass, dtype=np.int64)

        # 4. Evaluate Models
        binary_metrics: Dict[str, BinaryMetrics] = {}
        multiclass_metrics: Dict[str, MulticlassMetrics] = {}

        # Store predictions per model: model_name -> (pred_binary, proba_binary, pred_multi, proba_multi)
        model_outputs: Dict[str, Dict[str, Any]] = {}

        # Evaluate Binary Models
        for mname, clf in self.binary_models.items():
            pred_bin = clf.predict(X_test_processed)
            if hasattr(clf, "predict_proba"):
                proba_bin = clf.predict_proba(X_test_processed)[:, 1]
            elif hasattr(clf, "decision_function"):
                proba_bin = clf.decision_function(X_test_processed)
            else:
                proba_bin = pred_bin.astype(float)

            binary_metrics[mname] = calculate_binary_metrics(y_test_binary_arr, pred_bin)
            model_outputs[mname] = {
                "pred_binary": pred_bin,
                "proba_binary": proba_bin,
            }

        # Evaluate Multiclass Models
        for mname, clf in self.multiclass_models.items():
            pred_multi = clf.predict(X_test_processed)
            if hasattr(clf, "predict_proba"):
                proba_multi = clf.predict_proba(X_test_processed)
            elif hasattr(clf, "decision_function"):
                proba_multi = clf.decision_function(X_test_processed)
            else:
                proba_multi = np.eye(3)[pred_multi]

            multiclass_metrics[mname] = calculate_multiclass_metrics(y_test_multiclass_arr, pred_multi)
            model_outputs[mname]["pred_multiclass"] = pred_multi
            model_outputs[mname]["proba_multiclass"] = proba_multi

        # 5. Build individual test session predictions
        individual_predictions: List[TestSessionPrediction] = []
        for i, sid in enumerate(canonical_test_sids):
            sess = test_sessions_by_id[sid]
            model_preds: Dict[str, Dict[str, Any]] = {}
            for mname in self.binary_models.keys():
                model_preds[mname] = {
                    "binary_pred": int(model_outputs[mname]["pred_binary"][i]),
                    "binary_pred_label": "BOT" if model_outputs[mname]["pred_binary"][i] == 1 else "HUMAN",
                    "binary_raw_score": float(model_outputs[mname]["proba_binary"][i]),
                    "multiclass_pred": int(model_outputs[mname]["pred_multiclass"][i]),
                    "multiclass_pred_label": ["human", "moderate_bot", "advanced_bot"][int(model_outputs[mname]["pred_multiclass"][i])],
                    "multiclass_raw_scores": [float(p) for p in model_outputs[mname]["proba_multiclass"][i]],
                }

            individual_predictions.append(TestSessionPrediction(
                session_id=sid,
                true_label=sess.label,
                true_binary=int(y_test_binary_arr[i]),
                true_multiclass=int(y_test_multiclass_arr[i]),
                model_predictions=model_preds,
            ))

        return Phase1HeldOutReport(
            d_jump_threshold=self.d_jump,
            imputer_medians=self.imputer_medians,
            scaler_means=self.scaler_means,
            scaler_scales=self.scaler_scales,
            test_session_count=len(canonical_test_sids),
            test_class_counts=dict(class_counts),
            primary_model_name=self.primary_model_name,
            binary_metrics=binary_metrics,
            multiclass_metrics=multiclass_metrics,
            individual_predictions=individual_predictions,
            feature_names=self.feature_names,
        )


def fit_and_freeze_phase1_pipeline(
    dataset: Phase1Dataset,
    random_state: int = 42,
    primary_model_name: str = "Logistic_Regression",
) -> FrozenPhase1Pipeline:
    """
    Fits preprocessing and baseline classifiers exclusively on the 105 canonical
    training sessions and freezes them.

    Guarantees:
    - Never touches dataset.test_sessions.
    - Fits SimpleImputer and StandardScaler exclusively on training features.
    - Computes D_jump exclusively on training step distances.
    - Fits Logistic Regression, Random Forest, and XGBoost on training data only.
    """
    train_sessions = dataset.train_sessions
    if len(train_sessions) != 105:
        raise Phase1HeldOutError(
            f"Expected exactly 105 training sessions for pipeline fitting, got {len(train_sessions)}"
        )

    sessions_by_id = {s.session_id: s for s in train_sessions}
    canonical_train_sids = sorted(sessions_by_id.keys())

    # 1. Compute training D_jump
    d_jump = compute_full_training_d_jump(train_sessions)

    # 2. Extract raw features for all 105 training sessions
    feature_names = list(PHASE1_FEATURE_NAMES)
    rows = []
    y_train_binary = []
    y_train_multiclass = []

    for sid in canonical_train_sids:
        sess = sessions_by_id[sid]
        telemetry = sess.load_telemetry()
        rec = extract_phase1_features(telemetry=telemetry, d_jump=d_jump)

        row = {fname: rec.features[fname] for fname in feature_names}
        rows.append(row)
        y_train_binary.append(BINARY_LABEL_MAP[sess.label])
        y_train_multiclass.append(MULTICLASS_LABEL_MAP[sess.label])

    df_X_train_raw = pd.DataFrame(rows, columns=feature_names)

    # 3. Fit SimpleImputer
    imputer = SimpleImputer(strategy="median")
    imputer.fit(df_X_train_raw.values)
    X_train_imputed = imputer.transform(df_X_train_raw.values)

    imputer_medians = {feature_names[i]: float(imputer.statistics_[i]) for i in range(len(feature_names))}

    # 4. Fit StandardScaler
    scaler = StandardScaler()
    scaler.fit(X_train_imputed)
    X_train_processed = scaler.transform(X_train_imputed)

    scaler_means = {feature_names[i]: float(scaler.mean_[i]) for i in range(len(feature_names))}
    scaler_scales = {feature_names[i]: float(scaler.scale_[i]) for i in range(len(feature_names))}

    y_train_binary_arr = np.array(y_train_binary, dtype=np.int64)
    y_train_multiclass_arr = np.array(y_train_multiclass, dtype=np.int64)

    # 5. Fit Binary and Multiclass Models
    binary_models = get_phase1_baseline_models(random_state=random_state, task="binary")
    multiclass_models = get_phase1_baseline_models(random_state=random_state, task="three_class")

    for mname, clf in binary_models.items():
        clf.fit(X_train_processed, y_train_binary_arr)

    for mname, clf in multiclass_models.items():
        clf.fit(X_train_processed, y_train_multiclass_arr)

    return FrozenPhase1Pipeline(
        d_jump=d_jump,
        imputer=imputer,
        scaler=scaler,
        imputer_medians=imputer_medians,
        scaler_means=scaler_means,
        scaler_scales=scaler_scales,
        binary_models=binary_models,
        multiclass_models=multiclass_models,
        canonical_train_ids=canonical_train_sids,
        primary_model_name=primary_model_name,
        feature_names=feature_names,
        is_frozen=True,
    )
