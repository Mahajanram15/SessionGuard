"""
CrossTrace Phase 1: Preprocessing & Cross-Validation Pipeline.

Implements the zero-leakage cross-validation protocol and training-only
preprocessing pipeline specified in `docs/phase1-feature-extraction-v2.1.md` Section 8.

Enforces:
1. Exact 5-fold StratifiedKFold: n_splits=5, shuffle=True, random_state=42.
2. Deterministic lexicographical sorting of canonical training session IDs before fold assignment.
3. Fold-local D_jump estimation: Each fold calculates D_jump strictly from its 84 training sessions
   and applies that frozen threshold to its 21 validation sessions.
4. Training-only preprocessing: SimpleImputer(strategy='median') and StandardScaler/RobustScaler
   are fit strictly on training fold features; validation fold features are only transformed.
5. Strict metadata isolation: session_id, class_label, split, and other metadata NEVER enter
   the feature matrix X.
6. Test set quarantine: The 45-session test partition remains completely untouched and isolated.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union, Any
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler

from ml.data.phase1_loader import Phase1Dataset, Phase1SessionRecord
from ml.features.phase1_extractor import (
    PHASE1_FEATURE_NAMES,
    compute_d_jump_threshold,
    extract_phase1_features,
)


class Phase1PipelineError(Exception):
    """Base error for Phase 1 preprocessing and cross-validation pipeline."""
    pass


class Phase1LeakageError(Phase1PipelineError):
    """Raised when leakage across folds, partitions, or forbidden metadata is detected."""
    pass


FORBIDDEN_PHASE1_METADATA_COLUMNS: Set[str] = {
    "session_id",
    "label",
    "split",
    "tracks",
    "json_path",
    "target",
    "y",
    "y_binary",
    "y_multiclass",
    "class",
}

# Label encoders
BINARY_LABEL_MAP: Dict[str, int] = {
    "human": 0,
    "moderate_bot": 1,
    "advanced_bot": 1,
}

MULTICLASS_LABEL_MAP: Dict[str, int] = {
    "human": 0,
    "moderate_bot": 1,
    "advanced_bot": 2,
}


@dataclass
class Phase1FoldData:
    """Container holding all feature matrices, labels, thresholds, and transformers for a single CV fold."""
    fold_idx: int  # 1-indexed (1..5)
    train_session_ids: List[str]  # 84 session IDs
    val_session_ids: List[str]  # 21 session IDs
    d_jump: float  # Fold-specific D_jump computed strictly on train_session_ids
    X_train_raw: pd.DataFrame  # 84 x 11 raw features (may contain NaNs if N < N_min)
    X_val_raw: pd.DataFrame  # 21 x 11 raw features (may contain NaNs if N < N_min)
    X_train_processed: np.ndarray  # 84 x 11 imputed and scaled
    X_val_processed: np.ndarray  # 21 x 11 transformed with train-fitted imputer/scaler
    y_train_binary: np.ndarray  # Shape: (84,)
    y_val_binary: np.ndarray  # Shape: (21,)
    y_train_multiclass: np.ndarray  # Shape: (84,)
    y_val_multiclass: np.ndarray  # Shape: (21,)
    imputer: SimpleImputer
    scaler: Union[StandardScaler, RobustScaler]
    feature_names: Tuple[str, ...] = PHASE1_FEATURE_NAMES

    def validate_fold_integrity(self) -> None:
        """Asserts zero overlap, correct shapes, and absence of NaNs/Infs after processing."""
        # Check fold disjointness
        overlap = set(self.train_session_ids) & set(self.val_session_ids)
        if overlap:
            raise Phase1LeakageError(
                f"Fold {self.fold_idx} leakage: {len(overlap)} sessions in both train and val: {overlap}"
            )

        # Check partition sizes
        if len(self.train_session_ids) != 84:
            raise Phase1PipelineError(f"Fold {self.fold_idx}: expected 84 train sessions, got {len(self.train_session_ids)}")
        if len(self.val_session_ids) != 21:
            raise Phase1PipelineError(f"Fold {self.fold_idx}: expected 21 val sessions, got {len(self.val_session_ids)}")

        # Check feature shapes
        if self.X_train_processed.shape != (84, 11):
            raise Phase1PipelineError(f"Fold {self.fold_idx}: X_train_processed shape {self.X_train_processed.shape} != (84, 11)")
        if self.X_val_processed.shape != (21, 11):
            raise Phase1PipelineError(f"Fold {self.fold_idx}: X_val_processed shape {self.X_val_processed.shape} != (21, 11)")

        # Check finite values after imputation and scaling
        if not np.all(np.isfinite(self.X_train_processed)):
            raise Phase1PipelineError(f"Fold {self.fold_idx}: non-finite values in X_train_processed")
        if not np.all(np.isfinite(self.X_val_processed)):
            raise Phase1PipelineError(f"Fold {self.fold_idx}: non-finite values in X_val_processed")


@dataclass
class Phase1CVResult:
    """Container holding results across all 5 cross-validation folds."""
    folds: List[Phase1FoldData]
    canonical_train_ids: List[str]
    scaler_type: str
    imputer_strategy: str

    def get_fold(self, fold_idx: int) -> Phase1FoldData:
        for f in self.folds:
            if f.fold_idx == fold_idx:
                return f
        raise KeyError(f"Fold index {fold_idx} not found. Available: {[f.fold_idx for f in self.folds]}")


def _extract_raw_features_for_session_ids(
    sessions_by_id: Dict[str, Phase1SessionRecord],
    session_ids: Sequence[str],
    d_jump: float,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Extracts raw 11-feature vectors and labels for an exact sequence of session IDs.
    Guarantees no forbidden metadata enters the returned DataFrame.
    """
    rows = []
    y_binary = []
    y_multiclass = []

    for sid in session_ids:
        sess = sessions_by_id[sid]
        telemetry = sess.load_telemetry()
        rec = extract_phase1_features(telemetry=telemetry, d_jump=d_jump)

        row = {}
        for fname in PHASE1_FEATURE_NAMES:
            row[fname] = rec.features[fname]
        rows.append(row)

        y_binary.append(BINARY_LABEL_MAP[sess.label])
        y_multiclass.append(MULTICLASS_LABEL_MAP[sess.label])

    df_X = pd.DataFrame(rows, columns=list(PHASE1_FEATURE_NAMES))

    # Audit for forbidden columns
    forbidden = set(df_X.columns) & FORBIDDEN_PHASE1_METADATA_COLUMNS
    if forbidden:
        raise Phase1LeakageError(f"Feature matrix contains forbidden metadata columns: {forbidden}")

    return df_X, np.array(y_binary, dtype=np.int64), np.array(y_multiclass, dtype=np.int64)


def _collect_positive_step_distances(
    sessions_by_id: Dict[str, Phase1SessionRecord],
    session_ids: Sequence[str],
) -> List[float]:
    """
    Collects all strictly positive Euclidean step distances across a set of sessions.
    Used exclusively for training-fold D_jump estimation.
    """
    import math
    positive_dists: List[float] = []

    for sid in session_ids:
        sess = sessions_by_id[sid]
        telemetry = sess.load_telemetry()
        coords = telemetry.coords
        n_coords = len(coords)
        for i in range(n_coords - 1):
            dx = coords[i + 1][0] - coords[i][0]
            dy = coords[i + 1][1] - coords[i][1]
            dist = math.hypot(dx, dy)
            if dist > 0:
                positive_dists.append(dist)

    return positive_dists


def build_phase1_cross_validation_folds(
    dataset: Phase1Dataset,
    scaler_type: str = "standard",
    imputer_strategy: str = "median",
) -> Phase1CVResult:
    """
    Constructs the 5-fold cross-validation partitions and executes zero-leakage
    feature extraction and preprocessing across all folds.

    Args:
        dataset: Canonical Phase1Dataset.
        scaler_type: 'standard' for StandardScaler or 'robust' for RobustScaler.
        imputer_strategy: Strategy for SimpleImputer (default 'median').

    Returns:
        Phase1CVResult containing 5 verified Phase1FoldData objects.

    Raises:
        Phase1LeakageError: If test sessions or forbidden metadata are present.
    """
    # 1. Strictly isolate training sessions (45 test sessions MUST remain uninspected)
    train_sessions_list = dataset.train_sessions
    if len(train_sessions_list) != 105:
        raise Phase1PipelineError(f"Expected exactly 105 training sessions, got {len(train_sessions_list)}")

    sessions_by_id: Dict[str, Phase1SessionRecord] = {s.session_id: s for s in train_sessions_list}

    # 2. Mandatory lexicographical sorting of canonical training session IDs
    canonical_train_sids = sorted(sessions_by_id.keys())
    train_labels = [sessions_by_id[sid].label for sid in canonical_train_sids]

    # Verify class balance: exactly 35 per class
    from collections import Counter
    label_counts = Counter(train_labels)
    for lbl in ("human", "moderate_bot", "advanced_bot"):
        if label_counts[lbl] != 35:
            raise Phase1PipelineError(f"Class '{lbl}' count {label_counts[lbl]} != 35 in training set")

    # 3. Deterministic 5-fold StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    folds_data: List[Phase1FoldData] = []

    for fold_idx, (train_indices, val_indices) in enumerate(skf.split(canonical_train_sids, train_labels), start=1):
        fold_train_sids = [canonical_train_sids[i] for i in train_indices]
        fold_val_sids = [canonical_train_sids[i] for i in val_indices]

        # Audit fold composition: 84 train (28 per class), 21 val (7 per class)
        train_class_counts = Counter(sessions_by_id[sid].label for sid in fold_train_sids)
        val_class_counts = Counter(sessions_by_id[sid].label for sid in fold_val_sids)

        for lbl in ("human", "moderate_bot", "advanced_bot"):
            if train_class_counts[lbl] != 28:
                raise Phase1PipelineError(
                    f"Fold {fold_idx}: train class count for '{lbl}' is {train_class_counts[lbl]} != 28"
                )
            if val_class_counts[lbl] != 7:
                raise Phase1PipelineError(
                    f"Fold {fold_idx}: val class count for '{lbl}' is {val_class_counts[lbl]} != 7"
                )

        # 4. Fold-Local D_jump Estimation (computed ONLY on this fold's 84 training sessions)
        fold_train_positive_dists = _collect_positive_step_distances(
            sessions_by_id=sessions_by_id,
            session_ids=fold_train_sids,
        )
        fold_d_jump = compute_d_jump_threshold(fold_train_positive_dists, percentile=99.5, method="linear")

        # 5. Extract Raw Features using Fold-Specific D_jump
        X_train_raw, y_train_binary, y_train_multiclass = _extract_raw_features_for_session_ids(
            sessions_by_id=sessions_by_id,
            session_ids=fold_train_sids,
            d_jump=fold_d_jump,
        )

        X_val_raw, y_val_binary, y_val_multiclass = _extract_raw_features_for_session_ids(
            sessions_by_id=sessions_by_id,
            session_ids=fold_val_sids,
            d_jump=fold_d_jump,
        )

        # 6. Fit Imputer and Scaler Strictly on Training Fold Features
        imputer = SimpleImputer(strategy=imputer_strategy)
        X_train_imputed = imputer.fit_transform(X_train_raw)
        X_val_imputed = imputer.transform(X_val_raw)

        if scaler_type == "standard":
            scaler: Union[StandardScaler, RobustScaler] = StandardScaler()
        elif scaler_type == "robust":
            scaler = RobustScaler()
        else:
            raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Choose 'standard' or 'robust'.")

        X_train_processed = scaler.fit_transform(X_train_imputed)
        X_val_processed = scaler.transform(X_val_imputed)

        fold_data = Phase1FoldData(
            fold_idx=fold_idx,
            train_session_ids=fold_train_sids,
            val_session_ids=fold_val_sids,
            d_jump=fold_d_jump,
            X_train_raw=X_train_raw,
            X_val_raw=X_val_raw,
            X_train_processed=X_train_processed,
            X_val_processed=X_val_processed,
            y_train_binary=y_train_binary,
            y_val_binary=y_val_binary,
            y_train_multiclass=y_train_multiclass,
            y_val_multiclass=y_val_multiclass,
            imputer=imputer,
            scaler=scaler,
        )

        fold_data.validate_fold_integrity()
        folds_data.append(fold_data)

    return Phase1CVResult(
        folds=folds_data,
        canonical_train_ids=canonical_train_sids,
        scaler_type=scaler_type,
        imputer_strategy=imputer_strategy,
    )
