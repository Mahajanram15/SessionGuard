"""
CrossTrace Phase 1: Live Telemetry Adapter.

Bridges the live CrossTrace Browser SDK event stream (`BehaviorEvent[]`)
to the in-memory `Phase1ParsedTelemetry` dataclass consumed by the
Phase 1 behavioral feature extractor (`ml/features/phase1_extractor.py`).

Guarantees:
1. Strict schema compliance: Emits a valid `Phase1ParsedTelemetry` instance with matched
   coordinate-timestamp series (`len(coords) == len(timestamps)`).
2. Structural fidelity: Preserves original coordinates, timestamps, and arrival intervals.
   Never fabricates missing timestamps or coordinates.
3. Chronological sequence order: The canonical Phase 1 pipeline preserves raw event arrival order.
   Arrival-order timestamp regressions (negative delta-t) and duplicate timestamps (zero delta-t)
   remain observable in diagnostics and extractor metrics. Chronological sorting defaults to False
   and is strictly an explicit, non-standard diagnostic override.
4. Fail-closed sequence break handling: When a malformed movement event or explicit sequence break
   occurs, the adapter does NOT select the longest segment, concatenate disjoint segments, or
   bridge across breaks. Returning a partial movement sequence would bias kinematic features and
   distort click/scroll rate normalization denominators. Instead, the adapter preserves all valid
   segments in diagnostics for inspection and marks the session as unsuitable for feature extraction
   (fail-closed: empty movement series, `is_suitable_for_extraction=False`), ensuring broken sessions
   cannot produce misleading partial-session features.
5. Explicit validation & diagnostics: All anomalies (malformations, sequence breaks, duplicate dt,
   negative dt, zero-distance steps) are recorded in diagnostics.
6. Backward compatibility: Zero modifications to `ml/features/phase1_parser.py`,
   `ml/features/phase1_extractor.py`, `ml/features/extractor.py`, or `browser-sdk/`.
7. Empty session safety: Correctly handles sessions with zero events or zero movement events,
   yielding clean empty series that safely evaluate to NaNs under N_min gating.
"""

from dataclasses import dataclass, field
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ml.features.phase1_parser import (
    ClickEvent,
    Phase1ParsedTelemetry,
    ScrollEvent,
)

logger = logging.getLogger(__name__)


class Phase1LiveAdapterError(ValueError):
    """Base exception for Phase 1 live telemetry adapter failures."""
    pass


class Phase1MalformedEventError(Phase1LiveAdapterError):
    """Raised when an event has corrupt, missing, or non-finite fields under strict mode."""
    pass


class Phase1MissingFieldError(Phase1LiveAdapterError):
    """Raised when mandatory top-level event fields (e.g. event_type, client_timestamp) are absent."""
    pass


class Phase1SequenceBreakError(Phase1LiveAdapterError):
    """Raised when an event stream contains a sequence break or movement discontinuity under strict mode."""
    pass


BUTTON_MAP: Dict[Any, str] = {
    0: "l",
    1: "m",
    2: "r",
    "0": "l",
    "1": "m",
    "2": "r",
    "l": "l",
    "left": "l",
    "m": "m",
    "middle": "m",
    "r": "r",
    "right": "r",
}

# Explicit sequence-break marker event types
SEQUENCE_BREAK_EVENT_TYPES = frozenset({"sequence_break", "break", "gap", "discontinuity"})


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Helper to extract a field from either a dict or an object instance."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def adapt_live_events_to_phase1_telemetry(
    events: Sequence[Union[Dict[str, Any], Any]],
    session_id: str,
    sort_chronologically: bool = False,
    strict: bool = False,
) -> Phase1ParsedTelemetry:
    """
    Converts a sequence of live Browser SDK BehaviorEvent payloads into
    Phase1ParsedTelemetry for feature extraction.

    Args:
        events: Sequence of live BehaviorEvent dicts or objects.
        session_id: Canonical session identifier string.
        sort_chronologically: If True, performs a stable sort of events by client_timestamp.
                              If False (default), strictly preserves original event arrival order.
                              NOTE: Chronological sorting must NOT be enabled in the standard Phase 1
                              pipeline, as the frozen specification requires raw sequence fidelity so
                              negative delta-t intervals (clock skews/regressions) remain observable.
        strict: If True, raises Phase1MalformedEventError / Phase1MissingFieldError / Phase1SequenceBreakError
                on corrupt data or sequence breaks.
                If False (default), fails closed on sequence breaks: preserves valid segments in diagnostics
                for inspection, but returns an empty movement series and marks the session unsuitable
                for feature extraction, preventing biased partial-session features.

    Returns:
        Phase1ParsedTelemetry instance containing aligned coords, timestamps, clicks, and scrolls.

    Raises:
        Phase1LiveAdapterError: If session_id is empty or invalid.
        Phase1MalformedEventError: If strict=True and an event has malformed data.
        Phase1MissingFieldError: If strict=True and a required event attribute is missing.
        Phase1SequenceBreakError: If strict=True and an explicit sequence break occurs.
    """
    if not session_id or not isinstance(session_id, str):
        raise Phase1LiveAdapterError(f"session_id must be a non-empty string, got {session_id!r}")

    event_list = list(events) if events else []

    # Explicit handling of chronological sorting override
    if sort_chronologically:
        logger.warning(
            "sort_chronologically=True was explicitly requested for session %s. "
            "The canonical Phase 1 specification requires raw arrival sequence order so negative "
            "delta-t intervals remain observable. This override disables arrival sequence fidelity.",
            session_id,
        )
        if event_list:
            try:
                event_list = sorted(
                    event_list,
                    key=lambda ev: int(_get_field(ev, "client_timestamp", 0) or 0)
                )
            except Exception as e:
                if strict:
                    raise Phase1MalformedEventError(f"Failed to sort events chronologically: {e}")

    # Movement segmentation: collect contiguous valid movement runs
    current_segment_coords: List[Tuple[int, int]] = []
    current_segment_timestamps: List[int] = []
    movement_segments: List[Tuple[List[Tuple[int, int]], List[int]]] = []
    sequence_breaks: List[Dict[str, Any]] = []

    clicks: List[ClickEvent] = []
    scrolls: List[ScrollEvent] = []

    # Diagnostic counters
    malformed_events: List[Dict[str, Any]] = []
    mouse_move_count = 0
    mouse_click_count = 0
    scroll_count = 0
    other_event_count = 0

    def _trigger_sequence_break(reason: str, at_index: int) -> None:
        """Closes the current contiguous movement segment and records a sequence break."""
        nonlocal current_segment_coords, current_segment_timestamps
        if current_segment_coords:
            movement_segments.append((current_segment_coords, current_segment_timestamps))
            current_segment_coords = []
            current_segment_timestamps = []
        sequence_breaks.append({"index": at_index, "reason": reason})

    for idx, ev in enumerate(event_list):
        # 1. Validate top-level event structure
        event_type = _get_field(ev, "event_type")
        raw_ts = _get_field(ev, "client_timestamp")

        if not event_type or not isinstance(event_type, str):
            msg = f"Event at index {idx} missing valid 'event_type': {ev!r}"
            if strict:
                raise Phase1MissingFieldError(msg)
            malformed_events.append({"index": idx, "reason": msg})
            _trigger_sequence_break(msg, idx)
            continue

        # Check for explicit sequence-break marker event types
        if event_type in SEQUENCE_BREAK_EVENT_TYPES:
            if strict:
                raise Phase1SequenceBreakError(f"Explicit sequence-break event '{event_type}' at index {idx}")
            _trigger_sequence_break(f"Explicit sequence-break event '{event_type}'", idx)
            other_event_count += 1
            continue

        if raw_ts is None:
            msg = f"Event at index {idx} ({event_type}) missing 'client_timestamp'"
            if strict:
                raise Phase1MissingFieldError(msg)
            malformed_events.append({"index": idx, "reason": msg})
            if event_type == "mouse_move":
                _trigger_sequence_break(msg, idx)
            continue

        try:
            ts_float = float(raw_ts)
            if not math.isfinite(ts_float) or ts_float <= 0:
                raise ValueError(f"Timestamp must be positive finite, got {raw_ts}")
            ts_int = int(round(ts_float))
        except (ValueError, TypeError) as e:
            msg = f"Event at index {idx} ({event_type}) has invalid 'client_timestamp' {raw_ts!r}: {e}"
            if strict:
                raise Phase1MalformedEventError(msg)
            malformed_events.append({"index": idx, "reason": msg})
            if event_type == "mouse_move":
                _trigger_sequence_break(msg, idx)
            continue

        event_data = _get_field(ev, "event_data")
        if event_data is None or (not isinstance(event_data, dict) and not hasattr(event_data, "__dict__")):
            msg = f"Event at index {idx} ({event_type}) has missing or invalid 'event_data'"
            if strict:
                raise Phase1MalformedEventError(msg)
            malformed_events.append({"index": idx, "reason": msg})
            if event_type == "mouse_move":
                _trigger_sequence_break(msg, idx)
            continue

        # 2. Process based on event_type
        if event_type == "mouse_move":
            raw_x = _get_field(event_data, "x")
            raw_y = _get_field(event_data, "y")

            if raw_x is None or raw_y is None:
                msg = f"mouse_move at index {idx} missing 'x' or 'y' coordinates in event_data"
                if strict:
                    raise Phase1MalformedEventError(msg)
                malformed_events.append({"index": idx, "reason": msg})
                _trigger_sequence_break(msg, idx)
                continue

            try:
                x_val = float(raw_x)
                y_val = float(raw_y)
                if not (math.isfinite(x_val) and math.isfinite(y_val)):
                    raise ValueError(f"Non-finite coordinates: x={raw_x}, y={raw_y}")
                coord_x = int(round(x_val))
                coord_y = int(round(y_val))
            except (ValueError, TypeError) as e:
                msg = f"mouse_move at index {idx} has non-numeric coordinates (x={raw_x!r}, y={raw_y!r}): {e}"
                if strict:
                    raise Phase1MalformedEventError(msg)
                malformed_events.append({"index": idx, "reason": msg})
                _trigger_sequence_break(msg, idx)
                continue

            current_segment_coords.append((coord_x, coord_y))
            current_segment_timestamps.append(ts_int)
            mouse_move_count += 1

        elif event_type == "mouse_click":
            raw_btn = _get_field(event_data, "button", 0)
            btn_str = BUTTON_MAP.get(raw_btn, "l")
            clicks.append(ClickEvent(button=btn_str, token_index=idx))
            mouse_click_count += 1

        elif event_type == "scroll":
            delta_y = _get_field(event_data, "delta_y")
            delta_x = _get_field(event_data, "delta_x")
            scroll_mag: Optional[float] = None
            raw_val = "scroll"

            if delta_y is not None:
                try:
                    dy = float(delta_y)
                    if math.isfinite(dy):
                        scroll_mag = abs(dy)
                        raw_val = str(delta_y)
                except (ValueError, TypeError):
                    pass
            elif delta_x is not None:
                try:
                    dx = float(delta_x)
                    if math.isfinite(dx):
                        scroll_mag = abs(dx)
                        raw_val = str(delta_x)
                except (ValueError, TypeError):
                    pass

            scrolls.append(ScrollEvent(
                raw_value=raw_val,
                magnitude=scroll_mag,
                token_index=idx,
            ))
            scroll_count += 1

        else:
            other_event_count += 1

    # Close any open trailing movement segment
    if current_segment_coords:
        movement_segments.append((current_segment_coords, current_segment_timestamps))
        current_segment_coords = []
        current_segment_timestamps = []

    # 3. Fail-closed resolution:
    # A session must represent a complete, uninterrupted observation stream.
    # If a sequence break or malformed movement occurs:
    # - Do NOT select the longest segment (biases features and creates inconsistent denominators).
    # - Do NOT concatenate segments or bridge across breaks.
    # - Preserve all valid segments in diagnostics for audit/inspection.
    # - Return empty coords/timestamps and mark unsuitable for feature extraction (fail-closed).
    has_sequence_break = (len(sequence_breaks) > 0) or (len(movement_segments) > 1)

    if has_sequence_break:
        coords: List[Tuple[int, int]] = []
        timestamps: List[int] = []
        is_suitable = False
        status = "REJECTED_SEQUENCE_BREAK"
    elif len(movement_segments) == 1:
        coords, timestamps = movement_segments[0]
        is_suitable = True
        status = "OK"
    else:
        coords = []
        timestamps = []
        is_suitable = True
        status = "EMPTY_MOVEMENTS"

    # 4. Compute telemetry transition diagnostics on the adapted movement sequence
    n_moves = len(coords)
    duplicate_dt_count = 0
    negative_dt_count = 0
    zero_dist_count = 0

    if n_moves > 1:
        for i in range(n_moves - 1):
            dt = timestamps[i + 1] - timestamps[i]
            if dt == 0:
                duplicate_dt_count += 1
            elif dt < 0:
                negative_dt_count += 1

            dx = coords[i + 1][0] - coords[i][0]
            dy = coords[i + 1][1] - coords[i][1]
            if dx == 0 and dy == 0:
                zero_dist_count += 1

    valid_segments_payload = [
        {"coords": seg[0], "timestamps": seg[1], "length": len(seg[0])}
        for seg in movement_segments
    ]

    diagnostics: Dict[str, Any] = {
        "source": "live_browser_sdk_adapter",
        "status": status,
        "is_suitable_for_extraction": is_suitable,
        "total_events_received": len(event_list),
        "mouse_move_count": mouse_move_count,
        "mouse_click_count": mouse_click_count,
        "scroll_count": scroll_count,
        "other_event_count": other_event_count,
        "malformed_event_count": len(malformed_events),
        "malformed_events": malformed_events,
        "has_sequence_break": has_sequence_break,
        "sequence_break_count": len(sequence_breaks),
        "sequence_breaks": sequence_breaks,
        "total_movement_segments": len(movement_segments),
        "segment_lengths": [len(s[0]) for s in movement_segments],
        "valid_segments": valid_segments_payload,
        "selected_segment_length": len(coords),
        "duplicate_dt_count": duplicate_dt_count,
        "negative_dt_count": negative_dt_count,
        "zero_dist_count": zero_dist_count,
        "has_negative_interval": negative_dt_count > 0,
        "wall_clock_span_ms": (timestamps[-1] - timestamps[0]) if n_moves > 1 else 0,
        "chronologically_sorted": sort_chronologically,
        "sorting_applied": sort_chronologically,
    }

    return Phase1ParsedTelemetry(
        session_id=session_id,
        coords=coords,
        timestamps=timestamps,
        clicks=clicks,
        scrolls=scrolls,
        diagnostics=diagnostics,
    )


class Phase1LiveAdapter:
    """Class wrapper providing a stateless interface for live telemetry adaptation."""

    @staticmethod
    def adapt(
        events: Sequence[Union[Dict[str, Any], Any]],
        session_id: str,
        sort_chronologically: bool = False,
        strict: bool = False,
    ) -> Phase1ParsedTelemetry:
        """
        Converts live browser SDK BehaviorEvent telemetry into Phase1ParsedTelemetry.
        Defaults strictly to sort_chronologically=False to preserve raw arrival order.
        """
        return adapt_live_events_to_phase1_telemetry(
            events=events,
            session_id=session_id,
            sort_chronologically=sort_chronologically,
            strict=strict,
        )
