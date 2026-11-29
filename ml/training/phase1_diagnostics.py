"""
CrossTrace Phase 1: Feature-Dependence and Ablation Diagnostics.

Provides diagnostic tools to analyze feature distributions, class separation,
feature importances across CV folds, and leave-one-feature-out (LOFO) ablation
on the canonical Phase 1 training partition (105 sessions).

Enforces:
1. Strict training partition quarantine: Only the 105 training sessions are analyzed.
   The 45 held-out test sessions are NEVER loaded or inspected.
2. Cross-validation fidelity: Feature importances and LOFO ablation use the exact
   5-fold CV folds and fold-local preprocessing from `ml/features/phase1_pipeline.py`.
3. Scientific integrity: Identifies dataset-dependence artifacts (e.g., non-overlapping
   synthetic feature distributions) and explicitly disclaims them as generalizable production rules.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import clone

from ml.data.phase1_loader import Phase1Dataset, Phase1SessionRecord
from ml.features.phase1_extractor import (
    extract_phase1_features,
    PHASE1_FEATURE_NAMES,
    Phase1FeatureRecord,
)
from ml.features.phase1_pipeline import Phase1CVResult, Phase1FoldData
from ml.training.phase1_evaluator import (
    get_phase1_baseline_models,
    calculate_binary_metrics,
    calculate_multiclass_metrics,
)


@dataclass
class ClassFeatureDistribution:
    """Statistical summary for a single feature within a class."""
    min: float
    median: float
    mean: float
    std: float
    max: float
    range: float


@dataclass
class FeatureOverlapReport:
    """Overlap and variance diagnostics for a single feature."""
    feature_name: str
    is_constant: bool
    is_near_constant: bool
    human_range: Tuple[float, float]
    bot_range: Tuple[float, float]
    moderate_bot_range: Tuple[float, float]
    advanced_bot_range: Tuple[float, float]
    human_vs_bot_non_overlapping: bool
    moderate_vs_advanced_non_overlapping: bool
    all_three_non_overlapping: bool


@dataclass
class ModelImportanceSummary:
    """Mean and standard deviation of feature importances across CV folds."""
    model_name: str
    task: str
    feature_names: List[str]
    mean_importances: Dict[str, float]
    std_importances: Dict[str, float]
    ranked_features: List[str]


@dataclass
class LofoAblationResult:
    """Results of leave-one-feature-out ablation across 5 CV folds."""
    task: str
    model_name: str
    baseline_bal_acc: float
    baseline_macro_f1: float
    ablation_by_feature: Dict[str, Dict[str, float]]  # feature -> {bal_acc, delta_bal_acc, macro_f1, delta_macro_f1}


def compute_training_feature_dataframe(
    dataset: Phase1Dataset,
    d_jump_threshold: float = 79.006329,
) -> pd.DataFrame:
    """
    Extracts features for all 105 Phase 1 training sessions into a pandas DataFrame.
    Strictly verifies only training sessions are processed.
    """
    train_sessions = dataset.train_sessions
    if len(train_sessions) != 105:
        raise ValueError(f"Expected 105 training sessions, got {len(train_sessions)}")

    rows = []
    for s in train_sessions:
        tel = s.load_telemetry()
        rec = extract_phase1_features(tel, d_jump=d_jump_threshold)
        row = {
            "session_id": s.session_id,
            "label": s.label,
            "binary_label": 0 if s.label == "human" else 1,
        }
        row.update(rec.features)
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def compute_per_class_feature_distributions(
    df_features: pd.DataFrame,
) -> Dict[str, Dict[str, ClassFeatureDistribution]]:
    """
    Computes min, median, mean, standard deviation, max, and range for each of the
    11 frozen features grouped by class ('human', 'moderate_bot', 'advanced_bot').

    Returns:
        Dict: feature_name -> class_name -> ClassFeatureDistribution
    """
    classes = ["human", "moderate_bot", "advanced_bot"]
    distributions: Dict[str, Dict[str, ClassFeatureDistribution]] = {}

    for fname in PHASE1_FEATURE_NAMES:
        distributions[fname] = {}
        for cls_name in classes:
            sub = df_features[df_features["label"] == cls_name][fname].dropna()
            if len(sub) == 0:
                dist = ClassFeatureDistribution(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            else:
                dist = ClassFeatureDistribution(
                    min=float(sub.min()),
                    median=float(sub.median()),
                    mean=float(sub.mean()),
                    std=float(sub.std(ddof=1)) if len(sub) > 1 else 0.0,
                    max=float(sub.max()),
                    range=float(sub.max() - sub.min()),
                )
            distributions[fname][cls_name] = dist

    return distributions


def audit_class_distribution_overlap(
    df_features: pd.DataFrame,
) -> Dict[str, FeatureOverlapReport]:
    """
    Audits feature distributions for constant values and non-overlapping class boundaries.
    """
    reports: Dict[str, FeatureOverlapReport] = {}

    for fname in PHASE1_FEATURE_NAMES:
        col = df_features[fname].dropna()
        overall_std = float(col.std(ddof=1)) if len(col) > 1 else 0.0
        is_const = bool(overall_std == 0.0 or (col.max() == col.min()))
        is_near_const = bool(overall_std < 1e-6)

        h_sub = df_features[df_features["label"] == "human"][fname].dropna()
        m_sub = df_features[df_features["label"] == "moderate_bot"][fname].dropna()
        a_sub = df_features[df_features["label"] == "advanced_bot"][fname].dropna()
        bot_sub = df_features[df_features["label"] != "human"][fname].dropna()

        h_range = (float(h_sub.min()), float(h_sub.max()))
        bot_range = (float(bot_sub.min()), float(bot_sub.max()))
        m_range = (float(m_sub.min()), float(m_sub.max()))
        a_range = (float(a_sub.min()), float(a_sub.max()))

        # Non-overlapping human vs bot
        h_vs_bot_no_overlap = bool((h_range[1] < bot_range[0]) or (bot_range[1] < h_range[0]))

        # Non-overlapping moderate vs advanced
        m_vs_a_no_overlap = bool((m_range[1] < a_range[0]) or (a_range[1] < m_range[0]))

        # All three classes non-overlapping
        ranges = sorted([h_range, m_range, a_range], key=lambda r: r[0])
        all_three_no_overlap = bool(
            ranges[0][1] < ranges[1][0] and ranges[1][1] < ranges[2][0]
        )

        reports[fname] = FeatureOverlapReport(
            feature_name=fname,
            is_constant=is_const,
            is_near_constant=is_near_const,
            human_range=h_range,
            bot_range=bot_range,
            moderate_bot_range=m_range,
            advanced_bot_range=a_range,
            human_vs_bot_non_overlapping=h_vs_bot_no_overlap,
            moderate_vs_advanced_non_overlapping=m_vs_a_no_overlap,
            all_three_non_overlapping=all_three_no_overlap,
        )

    return reports


def compute_fold_feature_importances(
    cv_result: Phase1CVResult,
    task: str = "binary",
    random_state: int = 42,
) -> Dict[str, ModelImportanceSummary]:
    """
    Computes feature importances (or normalized coefficient magnitudes for linear models)
    across the 5 CV folds for each baseline model.
    """
    if task not in ("binary", "three_class"):
        raise ValueError(f"Task must be 'binary' or 'three_class', got {task}")

    models = get_phase1_baseline_models(random_state=random_state, task=task)
    summaries: Dict[str, ModelImportanceSummary] = {}
    feature_names = list(PHASE1_FEATURE_NAMES)

    for mname, mclf in models.items():
        fold_importances = []
        for fold in cv_result.folds:
            clf = clone(mclf)
            y_tr = fold.y_train_binary if task == "binary" else fold.y_train_multiclass
            clf.fit(fold.X_train_processed, y_tr)

            if mname == "Logistic_Regression":
                if task == "binary":
                    imp = np.abs(clf.coef_[0])
                else:
                    imp = np.mean(np.abs(clf.coef_), axis=0)
            elif hasattr(clf, "feature_importances_"):
                imp = clf.feature_importances_
            else:
                imp = np.zeros(len(feature_names))

            fold_importances.append(imp)

        arr = np.array(fold_importances)  # shape (5, 11)
        mean_arr = np.mean(arr, axis=0)
        std_arr = np.std(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean_arr)

        mean_dict = {feature_names[i]: float(mean_arr[i]) for i in range(len(feature_names))}
        std_dict = {feature_names[i]: float(std_arr[i]) for i in range(len(feature_names))}

        sorted_indices = np.argsort(-mean_arr)
        ranked = [feature_names[idx] for idx in sorted_indices]

        summaries[mname] = ModelImportanceSummary(
            model_name=mname,
            task=task,
            feature_names=feature_names,
            mean_importances=mean_dict,
            std_importances=std_dict,
            ranked_features=ranked,
        )

    return summaries


def run_leave_one_feature_out_ablation(
    cv_result: Phase1CVResult,
    task: str = "binary",
    random_state: int = 42,
) -> Dict[str, LofoAblationResult]:
    """
    Runs Leave-One-Feature-Out (LOFO) ablation across the 5 CV folds for all models.
    """
    if task not in ("binary", "three_class"):
        raise ValueError(f"Task must be 'binary' or 'three_class', got {task}")

    models = get_phase1_baseline_models(random_state=random_state, task=task)
    feature_names = list(PHASE1_FEATURE_NAMES)
    results: Dict[str, LofoAblationResult] = {}

    for mname, mclf in models.items():
        # 1. Baseline with all features
        base_bal_accs = []
        base_macro_f1s = []
        for fold in cv_result.folds:
            clf = clone(mclf)
            y_tr = fold.y_train_binary if task == "binary" else fold.y_train_multiclass
            y_val = fold.y_val_binary if task == "binary" else fold.y_val_multiclass
            clf.fit(fold.X_train_processed, y_tr)
            y_pred = clf.predict(fold.X_val_processed)

            if task == "binary":
                met = calculate_binary_metrics(y_val, y_pred)
            else:
                met = calculate_multiclass_metrics(y_val, y_pred)
            base_bal_accs.append(met.balanced_accuracy)
            base_macro_f1s.append(met.macro_f1)

        mean_base_acc = float(np.mean(base_bal_accs))
        mean_base_f1 = float(np.mean(base_macro_f1s))

        # 2. Ablate each feature
        ablation_dict: Dict[str, Dict[str, float]] = {}
        for i, dropped_feat in enumerate(feature_names):
            keep_indices = [idx for idx in range(len(feature_names)) if idx != i]
            abl_bal_accs = []
            abl_macro_f1s = []

            for fold in cv_result.folds:
                clf = clone(mclf)
                y_tr = fold.y_train_binary if task == "binary" else fold.y_train_multiclass
                y_val = fold.y_val_binary if task == "binary" else fold.y_val_multiclass

                X_tr = fold.X_train_processed[:, keep_indices]
                X_v = fold.X_val_processed[:, keep_indices]

                clf.fit(X_tr, y_tr)
                y_pred = clf.predict(X_v)

                if task == "binary":
                    met = calculate_binary_metrics(y_val, y_pred)
                else:
                    met = calculate_multiclass_metrics(y_val, y_pred)

                abl_bal_accs.append(met.balanced_accuracy)
                abl_macro_f1s.append(met.macro_f1)

            mean_abl_acc = float(np.mean(abl_bal_accs))
            mean_abl_f1 = float(np.mean(abl_macro_f1s))

            ablation_dict[dropped_feat] = {
                "bal_acc": mean_abl_acc,
                "delta_bal_acc": mean_abl_acc - mean_base_acc,
                "macro_f1": mean_abl_f1,
                "delta_macro_f1": mean_abl_f1 - mean_base_f1,
            }

        results[mname] = LofoAblationResult(
            task=task,
            model_name=mname,
            baseline_bal_acc=mean_base_acc,
            baseline_macro_f1=mean_base_f1,
            ablation_by_feature=ablation_dict,
        )

    return results


def evaluate_single_feature_separation(
    df_features: pd.DataFrame,
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluates 1D decision boundary separation performance for individual features
    on the 105 training sessions to document dataset-dependence artifacts.
    """
    diagnostics = {}

    # Diagnostic 1: scrolls_per_1000_moves > 1.0 -> Human
    # Human scrolls: [1.6004, 39.4170], Bot scrolls: [0.0, 0.4170]
    y_true_binary = df_features["binary_label"].values  # 0=human, 1=bot
    pred_human_scrolls = (df_features["scrolls_per_1000_moves"] > 1.0).values
    pred_bot_scrolls = np.where(pred_human_scrolls, 0, 1)

    met_scrolls = calculate_binary_metrics(y_true_binary, pred_bot_scrolls)
    diagnostics["scrolls_threshold_rule"] = {
        "rule": "scrolls_per_1000_moves > 1.0 => HUMAN, else BOT",
        "balanced_accuracy": met_scrolls.balanced_accuracy,
        "macro_f1": met_scrolls.macro_f1,
        "human_fpr": met_scrolls.human_fpr,
        "bot_fnr": met_scrolls.bot_fnr,
    }

    # Diagnostic 2: step_dist_iqr > 4.0 -> Human
    # Human step_dist_iqr: [4.9103, 10.7639], Bot step_dist_iqr: [0.0, 3.3137]
    pred_human_iqr = (df_features["step_dist_iqr"] > 4.0).values
    pred_bot_iqr = np.where(pred_human_iqr, 0, 1)

    met_iqr = calculate_binary_metrics(y_true_binary, pred_bot_iqr)
    diagnostics["step_dist_iqr_threshold_rule"] = {
        "rule": "step_dist_iqr > 4.0 => HUMAN, else BOT",
        "balanced_accuracy": met_iqr.balanced_accuracy,
        "macro_f1": met_iqr.macro_f1,
        "human_fpr": met_iqr.human_fpr,
        "bot_fnr": met_iqr.bot_fnr,
    }

    # Diagnostic 3: step_dist_median 3-class segmentation
    # Moderate: 1.0, Human: [3.0, 6.0], Advanced: [8.06, 8.25]
    y_true_multi = df_features["label"].map({"human": 0, "moderate_bot": 1, "advanced_bot": 2}).values
    step_med = df_features["step_dist_median"].values
    pred_multi_step = np.zeros(len(step_med), dtype=int)
    for i, sm in enumerate(step_med):
        if sm < 2.0:
            pred_multi_step[i] = 1  # moderate
        elif sm < 7.0:
            pred_multi_step[i] = 0  # human
        else:
            pred_multi_step[i] = 2  # advanced

    met_step_multi = calculate_multiclass_metrics(y_true_multi, pred_multi_step)
    diagnostics["step_dist_median_three_class_rule"] = {
        "rule": "< 2.0 => MODERATE, [2.0, 7.0) => HUMAN, >= 7.0 => ADVANCED",
        "balanced_accuracy": met_step_multi.balanced_accuracy,
        "macro_f1": met_step_multi.macro_f1,
    }

    # Diagnostic 4: speed_median 3-class segmentation
    # Moderate: [58.82, 62.50], Human: [187.50, 357.81], Advanced: [474.25, 500.00]
    speed_med = df_features["speed_median"].values
    pred_multi_speed = np.zeros(len(speed_med), dtype=int)
    for i, sm in enumerate(speed_med):
        if sm < 100.0:
            pred_multi_speed[i] = 1  # moderate
        elif sm < 400.0:
            pred_multi_speed[i] = 0  # human
        else:
            pred_multi_speed[i] = 2  # advanced

    met_speed_multi = calculate_multiclass_metrics(y_true_multi, pred_multi_speed)
    diagnostics["speed_median_three_class_rule"] = {
        "rule": "< 100.0 => MODERATE, [100.0, 400.0) => HUMAN, >= 400.0 => ADVANCED",
        "balanced_accuracy": met_speed_multi.balanced_accuracy,
        "macro_f1": met_speed_multi.macro_f1,
    }

    return diagnostics
