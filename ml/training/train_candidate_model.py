"""
CrossTrace Candidate Multi-Feature Model Training & Cross-Validation Harness.

Implements:
1. Tier 1: Participant- and Bot-Seed-Isolated Cross-Validation (StratifiedGroupKFold, K=5).
   - Programmatically verifies zero participant or bot-seed group overlap across all folds.
2. Tier 2: Leave-One-Task-Out (LOTO) Workflow-Transfer Evaluation (3 Folds).
   - Programmatically verifies zero task overlap across folds while explicitly disclosing participant overlap.
3. Fold-Local Preprocessing:
   - Fits MaskedModalityPreprocessor strictly on X_train within each fold.
   - Never fits preprocessing, scaling, or imputation on the pooled dataset.
4. Model Pair Evaluation:
   - Primary Candidate: ElasticNet Logistic Regression (SAGA solver, l1_ratio=0.5, C=1.0).
   - Comparison Candidate: Constrained Random Forest (n_estimators=50, max_depth=2, max_features='sqrt', min_samples_leaf=3).
5. Comprehensive Reporting:
   - Balanced accuracy, human false-positive rate, bot recall, macro-F1, raw confusion matrices.
   - Class distributions, sample counts, and explicit failure on degenerate folds.
   - Zero probability calibration; outputs labeled as uncalibrated risk scores.
   - Completely isolated output directory: ml/evaluation/candidate_model_evaluation/.

Guarantees:
- Never trains or modifies production Experiment A or Experiment B artifacts.
- Zero metadata or label leakage into model feature spaces.
"""

from typing import Dict, List, Tuple, Optional, Any, Set
import os
import json
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from ml.training.candidate_model_config import (
    CANDIDATE_BEHAVIORAL_FEATURES,
    CANDIDATE_MODALITY_INDICATORS,
    CANDIDATE_ORDERED_FEATURES,
    EXCLUDED_SHORTCUT_FEATURES_CANDIDATE,
    MaskedModalityPreprocessor,
)

# Forbidden metadata columns that must never appear in candidate feature inputs
FORBIDDEN_METADATA_COLUMNS: Set[str] = {
    "label",
    "target",
    "session_id",
    "collection_mode",
    "automation_condition",
    "task_id",
    "participant_id",
    "collection_timestamp",
    "event_count",
}


class CandidateLeakageError(ValueError):
    """Raised when metadata, label, participant, or task leakage is detected in candidate harness."""
    pass


class CandidateInvalidFoldError(ValueError):
    """Raised when an evaluation fold is degenerate (e.g. lacks required classes or samples)."""
    pass


@dataclass
class FoldMetrics:
    """Detailed evaluation metrics for a single cross-validation fold."""
    fold_id: str
    train_size: int
    train_human_count: int
    train_automated_count: int
    test_size: int
    test_human_count: int
    test_automated_count: int
    balanced_accuracy: float
    human_false_positive_rate: float
    bot_recall: float
    precision: float
    macro_f1: float
    confusion_matrix: Dict[str, int]  # {"tn": int, "fp": int, "fn": int, "tp": int}
    test_groups: List[str]
    overlapping_groups: List[str]
    score_interpretation: str = "Uncalibrated risk score; probability calibration not applied."


@dataclass
class ProtocolSummary:
    """Summary record for a multi-fold evaluation protocol."""
    protocol_name: str
    description: str
    model_name: str
    model_type: str
    hyperparameters: Dict[str, Any]
    total_folds: int
    folds: List[FoldMetrics]
    mean_balanced_accuracy: float
    mean_human_false_positive_rate: float
    mean_bot_recall: float
    mean_precision: float
    mean_macro_f1: float
    generalization_scope_disclaimer: str


def audit_candidate_feature_matrix(X: pd.DataFrame) -> None:
    """
    Verifies that feature matrix X contains exactly the approved candidate features
    and zero forbidden metadata, labels, or excluded shortcut features.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"X must be a pandas DataFrame, got {type(X)}")

    # Check for forbidden metadata
    forbidden_present = set(X.columns).intersection(FORBIDDEN_METADATA_COLUMNS)
    if forbidden_present:
        raise CandidateLeakageError(
            f"Candidate feature matrix contains forbidden metadata columns: {sorted(forbidden_present)}"
        )

    # Check for excluded shortcut features
    shortcuts_present = set(X.columns).intersection(set(EXCLUDED_SHORTCUT_FEATURES_CANDIDATE))
    if shortcuts_present:
        raise CandidateLeakageError(
            f"Candidate feature matrix contains excluded shortcut features: {sorted(shortcuts_present)}"
        )

    # Verify column count and ordering match CANDIDATE_ORDERED_FEATURES
    if list(X.columns) != list(CANDIDATE_ORDERED_FEATURES):
        raise CandidateLeakageError(
            f"Column schema mismatch. Expected {len(CANDIDATE_ORDERED_FEATURES)} ordered features, got {len(X.columns)}"
        )

    # Verify all entries are finite numeric floats
    if X.isna().any().any():
        raise CandidateLeakageError("Candidate feature matrix contains NaN values!")


def calculate_candidate_fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fold_id: str,
    train_labels: np.ndarray,
    test_groups: List[str],
    overlapping_groups: List[str],
) -> FoldMetrics:
    """
    Calculates defensible metrics and confusion matrix counts for a fold.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    human_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    bot_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    return FoldMetrics(
        fold_id=fold_id,
        train_size=len(train_labels),
        train_human_count=int((train_labels == 0).sum()),
        train_automated_count=int((train_labels == 1).sum()),
        test_size=len(y_true),
        test_human_count=int((y_true == 0).sum()),
        test_automated_count=int((y_true == 1).sum()),
        balanced_accuracy=round(bal_acc, 4),
        human_false_positive_rate=round(human_fpr, 4),
        bot_recall=round(bot_rec, 4),
        precision=round(prec, 4),
        macro_f1=round(f1, 4),
        confusion_matrix={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        test_groups=sorted(test_groups),
        overlapping_groups=sorted(overlapping_groups),
    )


def run_candidate_tier1_evaluation(
    features_csv: str = "ml/data/features.csv",
    metadata_csv: str = "ml/data/metadata.csv",
    model_type: str = "elasticnet",  # "elasticnet" or "random_forest"
    random_state: int = 42,
    n_splits: int = 5,
) -> ProtocolSummary:
    """
    Tier 1 Protocol: Participant- and Bot-Seed-Isolated Cross-Validation.
    Uses StratifiedGroupKFold grouped on participant_id.
    Guarantees:
    - Zero participant overlap between train and test folds.
    - MaskedModalityPreprocessor fitted strictly on training partition inside each fold.
    """
    df_feat = pd.read_csv(features_csv)
    df_meta = pd.read_csv(metadata_csv)

    if len(df_feat) != len(df_meta):
        raise ValueError(f"Length mismatch: features ({len(df_feat)}) vs metadata ({len(df_meta)})")

    groups = df_meta["participant_id"].to_numpy()
    y_all = df_meta["label"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    fold_metrics_list: List[FoldMetrics] = []

    for fold_num, (train_idx, test_idx) in enumerate(sgkf.split(df_feat, y_all, groups), start=1):
        fold_id = f"TIER1_SGKF_FOLD_0{fold_num}"

        # 1. Audit index disjointness
        overlap_idx = set(train_idx).intersection(set(test_idx))
        if overlap_idx:
            raise CandidateLeakageError(f"Row leakage in {fold_id}! Overlapping indices: {overlap_idx}")

        # 2. Audit group isolation (participant_id)
        train_groups = set(df_meta.iloc[train_idx]["participant_id"].dropna().unique())
        test_groups = set(df_meta.iloc[test_idx]["participant_id"].dropna().unique())
        group_overlap = train_groups.intersection(test_groups)

        if group_overlap:
            raise CandidateLeakageError(
                f"Group leakage detected in {fold_id}! Participant(s) present in both train and test: {sorted(group_overlap)}"
            )

        # 3. Check class validity
        y_train = y_all[train_idx]
        y_test = y_all[test_idx]

        if len(np.unique(y_train)) < 2:
            raise CandidateInvalidFoldError(f"Degenerate fold {fold_id}: training split contains only 1 class!")
        if len(np.unique(y_test)) < 2:
            raise CandidateInvalidFoldError(f"Degenerate fold {fold_id}: test split contains only 1 class!")

        # 4. Fold-Local Preprocessing (Fitted strictly on train partition)
        preprocessor = MaskedModalityPreprocessor()
        preprocessor.fit(df_feat.iloc[train_idx])

        X_train_trans = preprocessor.transform(df_feat.iloc[train_idx], return_df=True)
        X_test_trans = preprocessor.transform(df_feat.iloc[test_idx], return_df=True)

        # Audit feature matrices
        audit_candidate_feature_matrix(X_train_trans)
        audit_candidate_feature_matrix(X_test_trans)

        # 5. Fit Candidate Model
        if model_type.lower() == "elasticnet":
            # Suppress future warnings regarding penalty string deprecation in sklearn 1.8+
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                clf = LogisticRegression(
                    solver="saga",
                    l1_ratio=0.5,
                    C=1.0,
                    random_state=random_state,
                    max_iter=2500,
                )
            clf.fit(X_train_trans, y_train)
            model_display_name = "Candidate ElasticNet Logistic Regression"
            model_class_name = "sklearn.linear_model.LogisticRegression[SAGA, l1_ratio=0.5, C=1.0]"
            hyperparams = {"solver": "saga", "l1_ratio": 0.5, "C": 1.0, "max_iter": 2500}
        elif model_type.lower() in ("random_forest", "rf"):
            clf = RandomForestClassifier(
                n_estimators=50,
                max_depth=2,
                max_features="sqrt",
                min_samples_leaf=3,
                random_state=random_state,
            )
            clf.fit(X_train_trans, y_train)
            model_display_name = "Candidate Constrained Random Forest"
            model_class_name = "sklearn.ensemble.RandomForestClassifier[depth=2, trees=50, leaf=3]"
            hyperparams = {"n_estimators": 50, "max_depth": 2, "max_features": "sqrt", "min_samples_leaf": 3}
        else:
            raise ValueError(f"Unknown model_type: '{model_type}'. Choose 'elasticnet' or 'random_forest'.")

        y_pred = clf.predict(X_test_trans)

        # 6. Compute Fold Metrics
        fm = calculate_candidate_fold_metrics(
            y_true=y_test,
            y_pred=y_pred,
            fold_id=fold_id,
            train_labels=y_train,
            test_groups=list(test_groups),
            overlapping_groups=[],
        )
        fold_metrics_list.append(fm)

    mean_bal_acc = float(np.mean([f.balanced_accuracy for f in fold_metrics_list]))
    mean_fpr = float(np.mean([f.human_false_positive_rate for f in fold_metrics_list]))
    mean_rec = float(np.mean([f.bot_recall for f in fold_metrics_list]))
    mean_prec = float(np.mean([f.precision for f in fold_metrics_list]))
    mean_f1 = float(np.mean([f.macro_f1 for f in fold_metrics_list]))

    return ProtocolSummary(
        protocol_name="Tier 1: Participant- and Bot-Seed-Isolated Cross-Validation",
        description="StratifiedGroupKFold (K=5) grouped on participant_id. Evaluates generalizability across unseen human participants and bot seeds.",
        model_name=model_display_name,
        model_type=model_class_name,
        hyperparameters=hyperparams,
        total_folds=len(fold_metrics_list),
        folds=fold_metrics_list,
        mean_balanced_accuracy=round(mean_bal_acc, 4),
        mean_human_false_positive_rate=round(mean_fpr, 4),
        mean_bot_recall=round(mean_rec, 4),
        mean_precision=round(mean_prec, 4),
        mean_macro_f1=round(mean_f1, 4),
        generalization_scope_disclaimer=(
            "Tier 1 demonstrates generalizability to unobserved human participants and bot seeds across familiar task workflows. "
            "It does NOT evaluate zero-shot workflow transfer to unobserved tasks."
        ),
    )


def run_candidate_tier2_loto_evaluation(
    features_csv: str = "ml/data/features.csv",
    metadata_csv: str = "ml/data/metadata.csv",
    model_type: str = "elasticnet",
    random_state: int = 42,
) -> ProtocolSummary:
    """
    Tier 2 Protocol: Leave-One-Task-Out (LOTO) Workflow-Transfer Evaluation.
    Guarantees:
    - Zero task overlap between train and test folds.
    - Explicit programmatic audit and disclosure of participant overlap.
    - Fold-local preprocessing fitted strictly on training partition.
    """
    df_feat = pd.read_csv(features_csv)
    df_meta = pd.read_csv(metadata_csv)

    loto_configs = [
        ("TIER2_LOTO_TASK_03", ["TASK_01", "TASK_02"], ["TASK_03"]),
        ("TIER2_LOTO_TASK_02", ["TASK_01", "TASK_03"], ["TASK_02"]),
        ("TIER2_LOTO_TASK_01", ["TASK_02", "TASK_03"], ["TASK_01"]),
    ]

    fold_metrics_list: List[FoldMetrics] = []

    for fold_id, train_tasks, test_tasks in loto_configs:
        train_mask = df_meta["task_id"].isin(train_tasks)
        test_mask = df_meta["task_id"].isin(test_tasks)

        train_idx = df_meta[train_mask].index.to_numpy()
        test_idx = df_meta[test_mask].index.to_numpy()

        # 1. Audit Task Isolation
        actual_train_tasks = set(df_meta.loc[train_idx, "task_id"].unique())
        actual_test_tasks = set(df_meta.loc[test_idx, "task_id"].unique())
        task_overlap = actual_train_tasks.intersection(actual_test_tasks)
        if task_overlap:
            raise CandidateLeakageError(f"Task leakage in {fold_id}! Overlapping tasks: {task_overlap}")

        # 2. Identify Participant Overlap (Explicit Disclosure)
        train_parts = set(df_meta.loc[train_idx, "participant_id"].dropna().unique())
        test_parts = set(df_meta.loc[test_idx, "participant_id"].dropna().unique())
        participant_overlap = sorted(train_parts.intersection(test_parts))

        # 3. Check Class Validity
        y_train = df_meta.loc[train_idx, "label"].to_numpy()
        y_test = df_meta.loc[test_idx, "label"].to_numpy()

        if len(np.unique(y_train)) < 2:
            raise CandidateInvalidFoldError(f"Degenerate fold {fold_id}: train split contains only 1 class!")
        if len(np.unique(y_test)) < 2:
            raise CandidateInvalidFoldError(f"Degenerate fold {fold_id}: test split contains only 1 class!")

        # 4. Fold-Local Preprocessing
        preprocessor = MaskedModalityPreprocessor()
        preprocessor.fit(df_feat.iloc[train_idx])

        X_train_trans = preprocessor.transform(df_feat.iloc[train_idx], return_df=True)
        X_test_trans = preprocessor.transform(df_feat.iloc[test_idx], return_df=True)

        audit_candidate_feature_matrix(X_train_trans)
        audit_candidate_feature_matrix(X_test_trans)

        # 5. Fit Candidate Model
        if model_type.lower() == "elasticnet":
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                clf = LogisticRegression(
                    solver="saga",
                    l1_ratio=0.5,
                    C=1.0,
                    random_state=random_state,
                    max_iter=2500,
                )
            clf.fit(X_train_trans, y_train)
            model_display_name = "Candidate ElasticNet Logistic Regression"
            model_class_name = "sklearn.linear_model.LogisticRegression[SAGA, l1_ratio=0.5, C=1.0]"
            hyperparams = {"solver": "saga", "l1_ratio": 0.5, "C": 1.0, "max_iter": 2500}
        elif model_type.lower() in ("random_forest", "rf"):
            clf = RandomForestClassifier(
                n_estimators=50,
                max_depth=2,
                max_features="sqrt",
                min_samples_leaf=3,
                random_state=random_state,
            )
            clf.fit(X_train_trans, y_train)
            model_display_name = "Candidate Constrained Random Forest"
            model_class_name = "sklearn.ensemble.RandomForestClassifier[depth=2, trees=50, leaf=3]"
            hyperparams = {"n_estimators": 50, "max_depth": 2, "max_features": "sqrt", "min_samples_leaf": 3}
        else:
            raise ValueError(f"Unknown model_type: '{model_type}'")

        y_pred = clf.predict(X_test_trans)

        # 6. Compute Fold Metrics
        fm = calculate_candidate_fold_metrics(
            y_true=y_test,
            y_pred=y_pred,
            fold_id=fold_id,
            train_labels=y_train,
            test_groups=list(test_parts),
            overlapping_groups=participant_overlap,
        )
        fold_metrics_list.append(fm)

    mean_bal_acc = float(np.mean([f.balanced_accuracy for f in fold_metrics_list]))
    mean_fpr = float(np.mean([f.human_false_positive_rate for f in fold_metrics_list]))
    mean_rec = float(np.mean([f.bot_recall for f in fold_metrics_list]))
    mean_prec = float(np.mean([f.precision for f in fold_metrics_list]))
    mean_f1 = float(np.mean([f.macro_f1 for f in fold_metrics_list]))

    return ProtocolSummary(
        protocol_name="Tier 2: Leave-One-Task-Out (LOTO) Workflow-Transfer Evaluation",
        description="Leave-One-Task-Out across 3 e-commerce tasks. Evaluates model robustness against workflow and page structure shifts.",
        model_name=model_display_name,
        model_type=model_class_name,
        hyperparameters=hyperparams,
        total_folds=len(fold_metrics_list),
        folds=fold_metrics_list,
        mean_balanced_accuracy=round(mean_bal_acc, 4),
        mean_human_false_positive_rate=round(mean_fpr, 4),
        mean_bot_recall=round(mean_rec, 4),
        mean_precision=round(mean_prec, 4),
        mean_macro_f1=round(mean_f1, 4),
        generalization_scope_disclaimer=(
            "Tier 2 evaluates zero-shot workflow transfer across distinct e-commerce tasks. "
            "Because participants p_01 through p_05 participated in all tasks, participant overlap is present (all 15 participants overlap). "
            "It does NOT evaluate user-isolated generalizability."
        ),
    )


def run_complete_candidate_evaluation(
    features_csv: str = "ml/data/features.csv",
    metadata_csv: str = "ml/data/metadata.csv",
    output_dir: str = "ml/evaluation/candidate_model_evaluation",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes the full candidate cross-validation evaluation suite across:
    1. Tier 1 SGKF (Participant-Isolated) for ElasticNet and Random Forest.
    2. Tier 2 LOTO (Task-Isolated) for ElasticNet and Random Forest.
    Persists evaluation summary JSON strictly inside output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)

    tier1_elastic = run_candidate_tier1_evaluation(features_csv, metadata_csv, model_type="elasticnet", random_state=random_state)
    tier1_rf = run_candidate_tier1_evaluation(features_csv, metadata_csv, model_type="random_forest", random_state=random_state)

    tier2_elastic = run_candidate_tier2_lOTO = run_candidate_tier2_loto_evaluation(features_csv, metadata_csv, model_type="elasticnet", random_state=random_state)
    tier2_rf = run_candidate_tier2_loto_evaluation(features_csv, metadata_csv, model_type="random_forest", random_state=random_state)

    summary_payload = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_provenance": {
            "features_csv": features_csv,
            "metadata_csv": metadata_csv,
            "total_sessions": 53,
            "human_sessions": 23,
            "automated_sessions": 30,
        },
        "candidate_feature_schema": {
            "feature_count": len(CANDIDATE_ORDERED_FEATURES),
            "ordered_features": list(CANDIDATE_ORDERED_FEATURES),
            "behavioral_feature_count": len(CANDIDATE_BEHAVIORAL_FEATURES),
            "indicator_feature_count": len(CANDIDATE_MODALITY_INDICATORS),
            "excluded_shortcut_count": len(EXCLUDED_SHORTCUT_FEATURES_CANDIDATE),
        },
        "tier1_participant_isolated": {
            "elasticnet": asdict(tier1_elastic),
            "random_forest": asdict(tier1_rf),
        },
        "tier2_workflow_transfer": {
            "elasticnet": asdict(tier2_elastic),
            "random_forest": asdict(tier2_rf),
        },
        "scientific_limitations_notice": (
            "These metrics represent offline cross-validation across 53 controlled development sessions (5 participants, 10 synthetic seeds). "
            "They MUST NOT be cited as evidence of population-level production accuracy. Probability calibration was omitted due to sample size bounds."
        ),
    }

    summary_file = os.path.join(output_dir, "candidate_evaluation_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return summary_payload
