"""
CrossTrace Phase 1: Canonical Dataset Loader and Boundary Enforcer.

Loads and validates the Phase 1 Web Bot Detection Dataset as codified in
`docs/phase1-feature-extraction-v2.1.md`.

Enforces:
1. Strict Phase 2 quarantine: Rejects any path pointing into or containing Phase 2.
2. Exact canonical population: 150 unique sessions (50 Human, 50 Moderate Bot, 50 Advanced Bot).
3. Canonical train/test split: 105 train (35 per class) and 45 test (15 per class).
4. Shared-human deduplication: Shared human sessions across tracks are deduplicated by canonical `session_id`.
5. Exact annotation-to-telemetry resolution: Validates parent directory name and internal JSON `session_id`.
6. Strict error handling: Never silently ignores malformed records, missing files, or conflicting labels.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import json
import os

from ml.features.phase1_parser import (
    Phase1ParsedTelemetry,
    Phase1SessionIdMismatchError,
    parse_phase1_telemetry,
)


class Phase1LoaderError(Exception):
    """Base error for Phase 1 dataset loading failures."""
    pass


class Phase1QuarantineError(Phase1LoaderError):
    """Raised when an attempt is made to access Phase 2 or quarantined partitions."""
    pass


class Phase1AnnotationError(Phase1LoaderError):
    """Raised when annotation files contain malformed, duplicate, or missing data."""
    pass


class Phase1AnnotationConflictError(Phase1LoaderError):
    """Raised when conflicting labels or split assignments are detected for the same session ID."""
    pass


class Phase1MissingTelemetryError(Phase1LoaderError):
    """Raised when an annotated session ID has no corresponding mouse_movements.json on disk."""
    pass


VALID_PHASE1_LABELS: Set[str] = {"human", "moderate_bot", "advanced_bot"}
VALID_PHASE1_SPLITS: Set[str] = {"train", "test"}
VALID_PHASE1_TRACKS: Set[str] = {
    "humans_and_advanced_bots",
    "humans_and_moderate_bots",
}

FORBIDDEN_QUARANTINE_SUBSTRINGS: Tuple[str, ...] = (
    "phase2",
    "phase_2",
)


def audit_phase1_path_boundary(dataset_root: str) -> None:
    """
    Audits the dataset root path string to guarantee Phase 2 quarantine.

    Raises:
        Phase1QuarantineError: If dataset_root references Phase 2.
    """
    normalized = os.path.normpath(dataset_root).replace("\\", "/").lower()
    for forbidden in FORBIDDEN_QUARANTINE_SUBSTRINGS:
        if forbidden in normalized:
            raise Phase1QuarantineError(
                f"Quarantine Breach: Phase 1 loader forbidden to access path: '{dataset_root}' "
                f"(contains '{forbidden}')"
            )


@dataclass
class Phase1SessionRecord:
    """Represents a canonical Phase 1 session with annotation and telemetry binding."""
    session_id: str
    label: str
    split: str
    tracks: List[str]
    json_path: str
    _telemetry: Optional[Phase1ParsedTelemetry] = None

    def load_telemetry(self, verify_coordinates: bool = True) -> Phase1ParsedTelemetry:
        """
        Parses and returns the raw telemetry for this session. Caches the result.
        """
        if self._telemetry is None:
            if not os.path.exists(self.json_path):
                raise Phase1MissingTelemetryError(
                    f"Telemetry JSON missing for session '{self.session_id}': {self.json_path}"
                )
            with open(self.json_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
            self._telemetry = parse_phase1_telemetry(
                raw_data=raw_data,
                expected_session_id=self.session_id,
                verify_coordinate_identity=verify_coordinates,
            )
        return self._telemetry


@dataclass
class Phase1Dataset:
    """Container holding verified Phase 1 canonical sessions and split queries."""
    sessions: Dict[str, Phase1SessionRecord]
    dataset_root: str

    @property
    def all_sessions(self) -> List[Phase1SessionRecord]:
        return list(self.sessions.values())

    @property
    def train_sessions(self) -> List[Phase1SessionRecord]:
        return [s for s in self.sessions.values() if s.split == "train"]

    @property
    def test_sessions(self) -> List[Phase1SessionRecord]:
        return [s for s in self.sessions.values() if s.split == "test"]

    def get_session(self, session_id: str) -> Phase1SessionRecord:
        if session_id not in self.sessions:
            raise KeyError(f"Session '{session_id}' not found in canonical Phase 1 dataset")
        return self.sessions[session_id]

    def get_by_class(self, label: str, split: Optional[str] = None) -> List[Phase1SessionRecord]:
        if label not in VALID_PHASE1_LABELS:
            raise ValueError(f"Unknown class label '{label}'. Valid: {VALID_PHASE1_LABELS}")
        return [
            s for s in self.sessions.values()
            if s.label == label and (split is None or s.split == split)
        ]

    def get_canonical_train_ids(self, sorted_order: bool = True) -> List[str]:
        sids = [s.session_id for s in self.train_sessions]
        return sorted(sids) if sorted_order else sids

    def validate_invariants(self) -> None:
        """
        Validates the strict canonical partition counts codified in Section 2 of Spec v2.1:
        - Exactly 150 canonical sessions.
        - Exactly 105 training sessions (35 human, 35 moderate_bot, 35 advanced_bot).
        - Exactly 45 test sessions (15 human, 15 moderate_bot, 15 advanced_bot).
        """
        n_total = len(self.sessions)
        if n_total != 150:
            raise Phase1LoaderError(f"Expected 150 canonical sessions, found {n_total}")

        train_s = self.train_sessions
        test_s = self.test_sessions
        if len(train_s) != 105 or len(test_s) != 45:
            raise Phase1LoaderError(
                f"Split mismatch: expected 105 train / 45 test, got {len(train_s)} train / {len(test_s)} test"
            )

        for lbl in ("human", "moderate_bot", "advanced_bot"):
            n_train_lbl = len(self.get_by_class(lbl, split="train"))
            n_test_lbl = len(self.get_by_class(lbl, split="test"))
            if n_train_lbl != 35 or n_test_lbl != 15:
                raise Phase1LoaderError(
                    f"Class '{lbl}' count mismatch: expected 35 train / 15 test, got {n_train_lbl} / {n_test_lbl}"
                )


def parse_phase1_annotations(dataset_root: str) -> Dict[str, Dict[str, Any]]:
    """
    Parses all 4 Phase 1 annotation files, enforcing shared-human deduplication
    and cross-track consistency.

    Returns:
        Dict mapping canonical session_id -> {
            'session_id': str,
            'label': str,
            'split': str,
            'tracks': List[str],
        }
    """
    audit_phase1_path_boundary(dataset_root)
    ann_root = os.path.join(dataset_root, "annotations")
    if not os.path.isdir(ann_root):
        raise Phase1LoaderError(f"Annotations directory not found: {ann_root}")

    # Track -> Split file mappings
    expected_files = [
        ("humans_and_advanced_bots", "train"),
        ("humans_and_advanced_bots", "test"),
        ("humans_and_moderate_bots", "train"),
        ("humans_and_moderate_bots", "test"),
    ]

    session_records: Dict[str, Dict[str, Any]] = {}

    for track, split in expected_files:
        fpath = os.path.join(ann_root, track, split)
        if not os.path.isfile(fpath):
            raise Phase1AnnotationError(f"Missing required annotation file: {fpath}")

        with open(fpath, "r", encoding="utf-8") as f:
            lines = f.readlines()

        seen_in_file: Set[str] = set()

        for idx, line in enumerate(lines, 1):
            s = line.strip()
            if not s:
                continue

            parts = s.split()
            if len(parts) != 2:
                raise Phase1AnnotationError(
                    f"Malformed line {idx} in '{fpath}': expected '<session_id> <label>', got '{s}'"
                )

            sid, lbl = parts
            if lbl not in VALID_PHASE1_LABELS:
                raise Phase1AnnotationError(
                    f"Unknown label '{lbl}' at line {idx} in '{fpath}'. Valid: {VALID_PHASE1_LABELS}"
                )

            # Intra-file duplicate check
            if sid in seen_in_file:
                raise Phase1AnnotationError(
                    f"Duplicate session ID '{sid}' at line {idx} in '{fpath}'"
                )
            seen_in_file.add(sid)

            # Cross-file / cross-track check
            if sid in session_records:
                existing = session_records[sid]
                # Consistency assertion: label and split must match exactly
                if existing["label"] != lbl:
                    raise Phase1AnnotationConflictError(
                        f"Label conflict for session '{sid}': '{existing['label']}' vs '{lbl}'"
                    )
                if existing["split"] != split:
                    raise Phase1AnnotationConflictError(
                        f"Split conflict for session '{sid}': '{existing['split']}' vs '{split}'"
                    )
                if track not in existing["tracks"]:
                    existing["tracks"].append(track)
            else:
                session_records[sid] = {
                    "session_id": sid,
                    "label": lbl,
                    "split": split,
                    "tracks": [track],
                }

    return session_records


def resolve_phase1_json_path(dataset_root: str, session_id: str, tracks: List[str]) -> str:
    """
    Locates and verifies the raw mouse_movements.json file for a given session.
    """
    mouse_root = os.path.join(dataset_root, "data", "mouse_movements")

    for tr in tracks:
        cand_path = os.path.join(mouse_root, tr, session_id, "mouse_movements.json")
        if os.path.exists(cand_path):
            return cand_path

    # Try remaining tracks if not found
    for tr in VALID_PHASE1_TRACKS:
        if tr not in tracks:
            cand_path = os.path.join(mouse_root, tr, session_id, "mouse_movements.json")
            if os.path.exists(cand_path):
                return cand_path

    raise Phase1MissingTelemetryError(
        f"Could not find mouse_movements.json for session '{session_id}' under {mouse_root}"
    )


def load_phase1_dataset(
    dataset_root: str = "web_bot_detection_dataset/phase1",
    parse_all_telemetry: bool = False,
    validate_invariants: bool = True,
) -> Phase1Dataset:
    """
    Primary entry point to load the canonical Phase 1 dataset.

    Args:
        dataset_root: Path to `web_bot_detection_dataset/phase1`.
        parse_all_telemetry: If True, eagerly parses and validates telemetry for all 150 sessions.
        validate_invariants: If True, asserts the 150/105/45 split invariants.

    Returns:
        Phase1Dataset: Fully resolved canonical dataset.
    """
    audit_phase1_path_boundary(dataset_root)

    # 1. Parse annotations with deduplication
    raw_annotations = parse_phase1_annotations(dataset_root)

    # 2. Resolve telemetry paths and validate IDs
    sessions: Dict[str, Phase1SessionRecord] = {}
    for sid, meta in raw_annotations.items():
        json_path = resolve_phase1_json_path(
            dataset_root=dataset_root,
            session_id=sid,
            tracks=meta["tracks"],
        )

        record = Phase1SessionRecord(
            session_id=sid,
            label=meta["label"],
            split=meta["split"],
            tracks=meta["tracks"],
            json_path=json_path,
        )

        if parse_all_telemetry:
            record.load_telemetry()

        sessions[sid] = record

    dataset = Phase1Dataset(sessions=sessions, dataset_root=dataset_root)

    if validate_invariants:
        dataset.validate_invariants()

    return dataset
