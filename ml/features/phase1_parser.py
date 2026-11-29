"""
CrossTrace Phase 1: Raw Mouse Telemetry Parser.

Parses and validates the raw Phase 1 mouse telemetry format defined in
`docs/phase1-feature-extraction-v2.1.md`.

Schema fields parsed from `mouse_movements.json`:
- `session_id`: 26-character alphanumeric session join key.
- `total_behaviour`: Interleaved token sequence (e.g. `m(x,y)`, `c(l)`, `c(r)`, `c(m)`, `s(v)`).
- `mousemove_times`: Comma-separated integer timestamps corresponding to movement events.
- `mousemove_total_behaviour`: Concatenated `[x,y]` coordinate pairs.

Enforces:
1. Structural Invariant: N_coords == N_times == N_move_tokens.
2. Element-by-element coordinate alignment between `total_behaviour` and `mousemove_total_behaviour`.
3. Strict validation: no non-finite values, no fabricated timestamps, no silent array truncation.
4. Non-destructive event preservation: zero-duration and negative-duration intervals are preserved
   in sequence and tracked in diagnostic metadata.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
import math
import re


class Phase1ParserError(ValueError):
    """Base error for Phase 1 telemetry parsing failures."""
    pass


class Phase1MissingFieldError(Phase1ParserError):
    """Raised when one or more mandatory schema fields are missing."""
    pass


class Phase1MalformedDataError(Phase1ParserError):
    """Raised when JSON contents cannot be parsed or contain invalid non-numeric/non-finite data."""
    pass


class Phase1StructuralAlignmentError(Phase1ParserError):
    """Raised when N_coords, N_times, or N_move_tokens do not strictly match."""
    pass


class Phase1SessionIdMismatchError(Phase1ParserError):
    """Raised when the internal JSON session_id does not match the expected session_id."""
    pass


# Compiled regular expressions for Phase 1 token parsing
RE_COORD_PAIR = re.compile(r"\[(-?\d+),(-?\d+)\]")
RE_MOVE_TOKEN = re.compile(r"m\((-?\d+),(-?\d+)\)")
RE_CLICK_TOKEN = re.compile(r"c\(([lrm])\)")
RE_SCROLL_TOKEN = re.compile(r"s\(([^)]*)\)")
RE_ANY_TOKEN = re.compile(r"([a-z]+)\(([^)]*)\)")

REQUIRED_PHASE1_FIELDS = (
    "session_id",
    "total_behaviour",
    "mousemove_times",
    "mousemove_total_behaviour",
)


@dataclass(frozen=True)
class ClickEvent:
    """Represents a discrete mouse click token extracted from total_behaviour."""
    button: str  # 'l' (left), 'r' (right), or 'm' (middle)
    token_index: int  # Sequential token position within total_behaviour stream


@dataclass(frozen=True)
class ScrollEvent:
    """Represents a discrete scroll token extracted from total_behaviour."""
    raw_value: str  # Original argument string (e.g. '270', '1', '3')
    magnitude: Optional[float]  # Parsed numeric magnitude, if convertible
    token_index: int  # Sequential token position within total_behaviour stream


@dataclass
class Phase1ParsedTelemetry:
    """
    Validated and structured in-memory representation of Phase 1 mouse telemetry.
    """
    session_id: str
    coords: List[Tuple[int, int]]
    timestamps: List[int]
    clicks: List[ClickEvent] = field(default_factory=list)
    scrolls: List[ScrollEvent] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_moves(self) -> int:
        return len(self.coords)

    @property
    def n_clicks(self) -> int:
        return len(self.clicks)

    @property
    def n_scrolls(self) -> int:
        return len(self.scrolls)


def parse_phase1_telemetry(
    raw_data: Dict[str, Any],
    expected_session_id: Optional[str] = None,
    verify_coordinate_identity: bool = True,
) -> Phase1ParsedTelemetry:
    """
    Parses, validates, and checks alignment of raw Phase 1 mouse telemetry.

    Args:
        raw_data: Dictionary decoded from a Phase 1 `mouse_movements.json` file.
        expected_session_id: Optional session_id from annotation or path to verify against.
        verify_coordinate_identity: Whether to enforce exact element-by-element coordinate
                                   equality between `total_behaviour` and `mousemove_total_behaviour`.

    Returns:
        Phase1ParsedTelemetry: Structurally verified telemetry object with diagnostics.

    Raises:
        Phase1MissingFieldError: If required fields are absent.
        Phase1SessionIdMismatchError: If internal session_id != expected_session_id.
        Phase1StructuralAlignmentError: If lengths of times, coords, and move tokens differ.
        Phase1MalformedDataError: If non-numeric or non-finite values are encountered.
    """
    if not isinstance(raw_data, dict):
        raise Phase1MalformedDataError(f"Expected dict input, got {type(raw_data).__name__}")

    # 1. Mandatory field presence check
    missing = [f for f in REQUIRED_PHASE1_FIELDS if f not in raw_data]
    if missing:
        raise Phase1MissingFieldError(f"Missing required Phase 1 fields: {missing}")

    session_id = raw_data["session_id"]
    if not isinstance(session_id, str) or not session_id.strip():
        raise Phase1MalformedDataError(f"Invalid session_id field: {repr(session_id)}")
    session_id = session_id.strip()

    # 2. Session ID consistency check
    if expected_session_id is not None and session_id != expected_session_id:
        raise Phase1SessionIdMismatchError(
            f"Internal session_id '{session_id}' does not match expected '{expected_session_id}'"
        )

    total_behaviour = raw_data.get("total_behaviour")
    mousemove_times = raw_data.get("mousemove_times")
    mousemove_total_behaviour = raw_data.get("mousemove_total_behaviour")

    if not isinstance(total_behaviour, str):
        raise Phase1MalformedDataError("Field 'total_behaviour' must be a string")
    if not isinstance(mousemove_times, str):
        raise Phase1MalformedDataError("Field 'mousemove_times' must be a string")
    if not isinstance(mousemove_total_behaviour, str):
        raise Phase1MalformedDataError("Field 'mousemove_total_behaviour' must be a string")

    # 3. Parse movement timestamps
    times_trimmed = mousemove_times.strip()
    if times_trimmed:
        try:
            timestamps = [int(t.strip()) for t in times_trimmed.split(",") if t.strip()]
        except ValueError as exc:
            raise Phase1MalformedDataError(f"Failed to parse integer timestamp: {exc}") from exc
    else:
        timestamps = []

    # Check for negative timestamps (absolute timestamp values must be non-negative)
    for t in timestamps:
        if t < 0:
            raise Phase1MalformedDataError(f"Encountered negative absolute timestamp: {t}")

    # 4. Parse coordinates from mousemove_total_behaviour
    coords_raw = RE_COORD_PAIR.findall(mousemove_total_behaviour)
    try:
        coords = [(int(x), int(y)) for x, y in coords_raw]
    except ValueError as exc:
        raise Phase1MalformedDataError(f"Failed to parse coordinate pair: {exc}") from exc

    # 5. Parse token stream from total_behaviour
    move_tokens_raw = RE_MOVE_TOKEN.findall(total_behaviour)
    move_coords_from_tokens = [(int(x), int(y)) for x, y in move_tokens_raw]

    # Parse clicks and scrolls
    clicks: List[ClickEvent] = []
    scrolls: List[ScrollEvent] = []
    all_tokens = RE_ANY_TOKEN.findall(total_behaviour)

    for idx, (ttype, targ) in enumerate(all_tokens):
        if ttype == "c":
            if targ in ("l", "r", "m"):
                clicks.append(ClickEvent(button=targ, token_index=idx))
            else:
                # Still record unknown click button type under 'other'
                clicks.append(ClickEvent(button=targ, token_index=idx))
        elif ttype == "s":
            magnitude = None
            try:
                magnitude = float(targ)
            except ValueError:
                pass
            scrolls.append(ScrollEvent(raw_value=targ, magnitude=magnitude, token_index=idx))

    # 6. Structural Alignment Invariant: N_coords == N_times == N_move_tokens
    n_coords = len(coords)
    n_times = len(timestamps)
    n_moves = len(move_coords_from_tokens)

    if not (n_coords == n_times == n_moves):
        raise Phase1StructuralAlignmentError(
            f"Structural alignment mismatch for session '{session_id}': "
            f"N_coords={n_coords}, N_times={n_times}, N_move_tokens={n_moves}"
        )

    # 7. Coordinate element-by-element equality check
    if verify_coordinate_identity and coords != move_coords_from_tokens:
        raise Phase1StructuralAlignmentError(
            f"Coordinate mismatch between total_behaviour m(x,y) and "
            f"mousemove_total_behaviour [x,y] for session '{session_id}'"
        )

    # 8. Compute diagnostic metrics (without modifying or discarding observations)
    duplicate_dt_count = 0
    negative_dt_count = 0
    zero_dist_count = 0
    positive_interval_sum_ms = 0

    if n_times > 1:
        for i in range(n_times - 1):
            dt = timestamps[i + 1] - timestamps[i]
            if dt == 0:
                duplicate_dt_count += 1
            elif dt < 0:
                negative_dt_count += 1
            else:
                positive_interval_sum_ms += dt

            dx = coords[i + 1][0] - coords[i][0]
            dy = coords[i + 1][1] - coords[i][1]
            if dx == 0 and dy == 0:
                zero_dist_count += 1

    wall_clock_span_ms = (timestamps[-1] - timestamps[0]) if n_times > 1 else 0

    diagnostics = {
        "n_moves": n_moves,
        "n_clicks": len(clicks),
        "n_scrolls": len(scrolls),
        "duplicate_dt_count": duplicate_dt_count,
        "negative_dt_count": negative_dt_count,
        "has_negative_interval": negative_dt_count > 0,
        "zero_dist_count": zero_dist_count,
        "wall_clock_span_ms": wall_clock_span_ms,
        "positive_interval_sum_ms": positive_interval_sum_ms,
    }

    return Phase1ParsedTelemetry(
        session_id=session_id,
        coords=coords,
        timestamps=timestamps,
        clicks=clicks,
        scrolls=scrolls,
        diagnostics=diagnostics,
    )
