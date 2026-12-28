"""Per-image review state shared by the production review editor and session storage.

The module owns human review flags, manual geometry edits, and deterministic
derived counts for one image.  The association code is reused read-only;
``result.nuclei_labels`` is never modified in place (draw/delete replace it
with a fresh copy).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any, Optional

import cv2
import numpy as np
from skimage.measure import regionprops

from .associate import (
    BORDER_UNCERTAIN_REASON,
    associate_parasites_to_cells,
    compute_stats,
    effective_border_state,
)
from .config import DetectionConfig
from .nuclei import NucleusDetection, rasterize_nuclei_labels
from .parasites import ParasiteDetection

_SELECTION_KINDS = ("nucleus", "parasite")
_RECLASSIFY_KINDS = {
    "reclassify_amastigote": "amastigote",
    "reclassify_trypomastigote": "trypomastigote",
    "reclassify_extracellular": "extracellular",
}
_ADD_KINDS = {
    "add_amastigote": "amastigote",
    "add_trypomastigote": "trypomastigote",
    "add_extracellular": "extracellular",
}
_MISSING = object()

_BORDER_STATES = ("in", "out")
_COUNT_STATES = ("excluded_border", "excluded_manual", "unassigned_manual")


def _require_field(raw: dict, key: str, label: str = "review") -> Any:
    if key not in raw:
        raise ValueError(f"Review '{label}' is missing required field '{key}'.")
    return raw[key]


def _parse_review_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Review '{label}' must be an integer.")
    return int(value)


def _parse_review_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Review '{label}' must be a boolean.")
    return value


def _parse_id_list(raw: dict, key: str) -> set[int]:
    value = _require_field(raw, key)
    if not isinstance(value, list):
        raise ValueError(f"Review '{key}' must be a list of integer IDs.")
    return {_parse_review_int(item, key) for item in value}


def _parse_id_map(value: Any, label: str) -> dict[int, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Review '{label}' must be a JSON object keyed by object ID.")
    parsed: dict[int, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(f"Review '{label}' keys must be integer ID strings.")
        try:
            object_id = int(key)
        except ValueError as exc:
            raise ValueError(f"Review '{label}' has invalid ID key {key!r}.") from exc
        if str(object_id) != key:
            raise ValueError(f"Review '{label}' has invalid ID key {key!r}.")
        parsed[object_id] = item
    return parsed


def _parse_discarded_nucleus_runs(
    value: Any, discarded_ids: set[int]
) -> dict[int, tuple[tuple[int, int, int], ...]]:
    raw = _parse_id_map(value, "discarded_nucleus_runs")
    parsed: dict[int, tuple[tuple[int, int, int], ...]] = {}
    for nucleus_id, entries in raw.items():
        label = f"discarded_nucleus_runs[{nucleus_id}]"
        if not isinstance(entries, (list, tuple)) or not entries:
            raise ValueError(
                f"Review '{label}' must be a non-empty list of [row, start, end] runs."
            )
        runs: list[tuple[int, int, int]] = []
        prev_row = -1
        prev_end = -1
        for index, run in enumerate(entries):
            if not isinstance(run, (list, tuple)) or len(run) != 3:
                raise ValueError(
                    f"Review '{label}[{index}]' must be [row, start, end]."
                )
            row = _parse_review_int(run[0], f"{label}[{index}].row")
            start = _parse_review_int(run[1], f"{label}[{index}].start")
            end = _parse_review_int(run[2], f"{label}[{index}].end")
            if row < 0 or start < 0:
                raise ValueError(
                    f"Review '{label}[{index}]' must have non-negative row and start."
                )
            if end <= start:
                raise ValueError(
                    f"Review '{label}[{index}]' must have end > start."
                )
            if row < prev_row or (row == prev_row and start < prev_end):
                raise ValueError(
                    f"Review '{label}' runs must be sorted by row and start "
                    "without overlap."
                )
            runs.append((row, start, end))
            prev_row = row
            prev_end = end
        parsed[nucleus_id] = tuple(runs)
    stray = sorted(set(parsed) - discarded_ids)
    if stray:
        raise ValueError(
            "Review 'discarded_nucleus_runs' contains nucleus ID(s) that are not "
            f"discarded: {stray}."
        )
    return parsed


def _parse_moved_parasite_origins(
    value: Any,
) -> dict[int, tuple[float, float]]:
    raw = _parse_id_map(value, "moved_parasite_origins")
    parsed: dict[int, tuple[float, float]] = {}
    for parasite_id, point in raw.items():
        label = f"moved_parasite_origins[{parasite_id}]"
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"Review '{label}' must be an [x, y] point.")
        x, y = point
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
        ):
            raise ValueError(
                f"Review '{label}' coordinates must be finite numbers."
            )
        try:
            fx, fy = float(x), float(y)
        except OverflowError as exc:
            raise ValueError(
                f"Review '{label}' coordinates must be finite numbers."
            ) from exc
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ValueError(
                f"Review '{label}' coordinates must be finite numbers."
            )
        parsed[parasite_id] = (fx, fy)
    return parsed


def _mask_to_runs(mask: np.ndarray) -> tuple[tuple[int, int, int], ...]:
    """Encode a binary mask as sorted non-overlapping horizontal [start, end) runs."""
    runs: list[tuple[int, int, int]] = []
    rows = np.flatnonzero(np.any(mask, axis=1))
    for row in rows.tolist():
        row_mask = np.asarray(mask[row], dtype=np.uint8)
        padded = np.concatenate(([0], row_mask, [0]))
        changes = np.flatnonzero(np.diff(padded))
        for start, end in zip(changes[0::2].tolist(), changes[1::2].tolist()):
            runs.append((int(row), int(start), int(end)))
    return tuple(runs)


def _parse_review_object(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"Review '{label}' must be a JSON object.")
    return value


def _parse_review_points(value: Any, label: str) -> list[tuple[float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"Review '{label}' must have at least 3 vertices.")
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"Review '{label}' has an invalid vertex.")
        for coordinate in point:
            if isinstance(coordinate, bool) or not isinstance(
                coordinate, (int, float)
            ):
                raise ValueError(
                    f"Review '{label}' coordinates must be finite numbers."
                )
    try:
        return _normalize_points(value, label)
    except ValueError as exc:
        raise ValueError(f"Review '{label}': {exc}") from exc


def _parse_selection(selection: Any) -> tuple[str, int]:
    if selection is None:
        raise ValueError("Select a nucleus or a parasite.")
    if not isinstance(selection, (tuple, list)) or len(selection) != 2:
        raise ValueError("Invalid selection.")
    kind, raw_id = selection
    if kind not in _SELECTION_KINDS:
        raise ValueError("Invalid object kind.")
    if isinstance(raw_id, bool) or not isinstance(raw_id, (int, np.integer)):
        raise ValueError("Invalid object ID.")
    return str(kind), int(raw_id)


def _normalize_points(payload: Any, label: str) -> list[tuple[float, float]]:
    if not isinstance(payload, (list, tuple)) or len(payload) < 3:
        raise ValueError(f"The {label} polygon needs at least 3 vertices.")
    points: list[tuple[float, float]] = []
    for item in payload:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Invalid vertex in the {label} polygon.")
        try:
            x = float(item[0])
            y = float(item[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid coordinates in the {label} polygon."
            ) from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Non-finite coordinates in the {label} polygon.")
        points.append((x, y))
    contour = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    area = abs(float(cv2.contourArea(contour)))
    if area <= 1e-6:
        raise ValueError(f"The {label} polygon must have area greater than zero.")
    return points


def _normalize_point(payload: Any) -> tuple[float, float]:
    if not isinstance(payload, (list, tuple)) or len(payload) != 2:
        raise ValueError("An (x, y) point is required.")
    try:
        x = float(payload[0])
        y = float(payload[1])
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid point coordinates.") from exc
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Point coordinates must be finite.")
    return x, y


def _owner_id(payload: Any) -> int:
    value = payload
    if isinstance(payload, (tuple, list)):
        if (
            len(payload) == 2
            and payload[0] == "nucleus"
            and not isinstance(payload[1], bool)
            and isinstance(payload[1], (int, np.integer))
        ):
            value = payload[1]
        else:
            raise ValueError("Select a valid target nucleus.")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("Select a valid target nucleus.")
    return int(value)


def _shape(result: Any) -> Optional[tuple[int, int]]:
    height = int(getattr(result, "image_height", 0) or 0)
    width = int(getattr(result, "image_width", 0) or 0)
    if height > 0 and width > 0:
        return height, width
    labels = getattr(result, "nuclei_labels", None)
    if labels is not None:
        array = np.asarray(labels)
        if array.ndim == 2:
            return int(array.shape[0]), int(array.shape[1])
    return None


def _rasterize_polygon_crop(
    points: Any, shape: tuple[int, int]
) -> Optional[tuple[np.ndarray, int, int]]:
    """Rasterize within the image using the contour editor's fixed-point grid."""
    height, width = int(shape[0]), int(shape[1])
    if height <= 0 or width <= 0:
        return None
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
        return None
    xs = pts[:, 0]
    ys = pts[:, 1]
    if not np.all(np.isfinite(pts)) or np.max(np.abs(pts)) > (2**31 - 1) / 256:
        return None
    x0 = max(0, int(math.floor(float(xs.min()))))
    x1 = min(width, int(math.ceil(float(xs.max()))) + 1)
    y0 = max(0, int(math.floor(float(ys.min()))))
    y1 = min(height, int(math.ceil(float(ys.max()))) + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    fixed = np.rint(pts * 256)
    fixed -= (x0 * 256, y0 * 256)
    if fixed.min() < -(2**31) or fixed.max() >= 2**31:
        return None
    crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    try:
        cv2.fillPoly(
            crop,
            [fixed.astype(np.int32).reshape(-1, 1, 2)],
            1,
            shift=8,
        )
    except cv2.error:
        return None
    return crop != 0, x0, y0


def _edge_distance(x: float, y: float, width: int, height: int) -> float:
    return float(min(x, y, (width - 1) - x, (height - 1) - y))


def _center_in_region(
    region: Optional[np.ndarray], x: float, y: float, height: int, width: int
) -> bool:
    if region is None:
        return True
    cx = int(round(float(x)))
    cy = int(round(float(y)))
    return 0 <= cy < height and 0 <= cx < width and bool(region[cy, cx])


@dataclass
class ReviewState:
    """Review flags, manual overrides and derived statistics for one image."""

    config: DetectionConfig = field(default_factory=DetectionConfig)
    excluded_nuclei: set[int] = field(default_factory=set)
    discarded_nuclei: set[int] = field(default_factory=set)
    # Sparse immutable original label footprints of discarded nuclei, archived
    # when a geometry edit first replaces the legacy intact label mask.
    discarded_nucleus_runs: dict[int, tuple[tuple[int, int, int], ...]] = field(
        default_factory=dict
    )
    discarded_parasites: set[int] = field(default_factory=set)
    # Reviewer-created origin for this review session only.  Origin is
    # tracked here, never inferred from the manual display flag; imported and
    # detector marks stay discardable instead of deletable.
    created_nuclei: set[int] = field(default_factory=set)
    created_parasites: set[int] = field(default_factory=set)
    territories: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    # Active territories whose persisted polygon fails the topology gate (for
    # example a legacy outline that no longer contains its nucleus or covers
    # another active object).  They stay editable/deletable but are suspended:
    # excluded from association and ordinary topology checks until repaired or
    # removed.  Derived on load, never serialized.
    territories_needing_repair: set[int] = field(default_factory=set)
    locked_nuclei: set[int] = field(default_factory=set)
    # Geometry-only nucleus locks (CH1): protect shape/territory/delete/discard
    # without freezing associations, membership, counts or border state.
    geometry_locked_nuclei: set[int] = field(default_factory=set)
    locked_parasites: set[int] = field(default_factory=set)

    # Monotonic ID watermarks: valid IDs are never reused after delete+add.
    _next_nucleus_id: int = 1
    _next_parasite_id: int = 1
    # Explicit unassign survives recalculate (until assign/reclassify/unlock).
    _unassigned_ids: set[int] = field(default_factory=set)
    # A manually chosen kind survives production demotion even without an owner.
    _manual_kind_ids: set[int] = field(default_factory=set)
    # Only explicit owner choices pin an owner; automatic links stay relinkable.
    _explicit_owner_ids: set[int] = field(default_factory=set)
    # Detector parasites explicitly repositioned by the reviewer.
    _moved_parasites: set[int] = field(default_factory=set)
    # Original detector coordinates of the first move for automatically
    # detected/imported parasites, so CH2 merges suppress both footprints.
    _moved_parasite_origins: dict[int, tuple[float, float]] = field(
        default_factory=dict
    )
    # Frozen lock state: (border_state, reason, membrane_unknown, included)
    _locked_nucleus_state: dict[int, tuple[Optional[str], Optional[str], bool, bool]] = field(
        default_factory=dict
    )
    _pre_discard_count_state: dict[int, Optional[str]] = field(default_factory=dict)
    # Human edits awaiting deterministic reassociation.  Serialized so a
    # session saved before recalculation reopens with its pending work visible
    # to the editor and export worker.  Timers, undo stacks, gestures and
    # camera state stay editor-only and are never serialized.
    pending_edits: int = 0

    # ------------------------------------------------------------ persistence

    @classmethod
    def from_unreviewed(
        cls, config: DetectionConfig, parasites: list[ParasiteDetection]
    ) -> ReviewState:
        """Import legacy manual links before the first review edit."""
        return cls(
            config=copy.deepcopy(config),
            _explicit_owner_ids={
                int(p.id) for p in parasites
                if p.kind == "amastigote" and p.manual and p.assigned_cell_id is not None
            },
        )

    def to_dict(self) -> dict:
        """Serialize reviewer decisions for one image.

        Automatic diagnostics, derived counts, and the detection config are
        intentionally excluded: load rebuilds counts from the session config
        and the stored decisions.
        """
        payload = {
            "pending_edits": int(self.pending_edits),
            "excluded_nuclei": sorted(int(v) for v in self.excluded_nuclei),
            "discarded_nuclei": sorted(int(v) for v in self.discarded_nuclei),
            "discarded_parasites": sorted(int(v) for v in self.discarded_parasites),
            "created_nuclei": sorted(int(v) for v in self.created_nuclei),
            "created_parasites": sorted(int(v) for v in self.created_parasites),
            "territories": {
                str(int(nucleus_id)): [
                    [float(x), float(y)] for x, y in points
                ]
                for nucleus_id, points in sorted(self.territories.items())
            },
            "locked_nuclei": sorted(int(v) for v in self.locked_nuclei),
            "geometry_locked_nuclei": sorted(
                int(v) for v in self.geometry_locked_nuclei
            ),
            "locked_parasites": sorted(int(v) for v in self.locked_parasites),
            "unassigned_parasites": sorted(int(v) for v in self._unassigned_ids),
            "manual_kind_parasites": sorted(int(v) for v in self._manual_kind_ids),
            "explicit_owner_parasites": sorted(
                int(v) for v in self._explicit_owner_ids
            ),
            "locked_nucleus_states": {
                str(int(nucleus_id)): {
                    "border_state": state[0],
                    "border_uncertain_reason": state[1],
                    "membrane_unknown": bool(state[2]),
                    "included": bool(state[3]),
                }
                for nucleus_id, state in sorted(
                    self._locked_nucleus_state.items()
                )
            },
            "pre_discard_count_states": {
                str(int(parasite_id)): state
                for parasite_id, state in sorted(
                    self._pre_discard_count_state.items()
                )
            },
            "next_nucleus_id": int(self._next_nucleus_id),
            "next_parasite_id": int(self._next_parasite_id),
        }
        if self.discarded_nucleus_runs:
            payload["discarded_nucleus_runs"] = {
                str(int(nucleus_id)): [
                    [int(row), int(start), int(end)] for row, start, end in runs
                ]
                for nucleus_id, runs in sorted(
                    self.discarded_nucleus_runs.items()
                )
            }
        if self._moved_parasites:
            payload["moved_parasites"] = sorted(
                int(v) for v in self._moved_parasites
            )
        if self._moved_parasite_origins:
            payload["moved_parasite_origins"] = {
                str(int(parasite_id)): [float(x), float(y)]
                for parasite_id, (x, y) in sorted(
                    self._moved_parasite_origins.items()
                )
            }
        return payload

    @classmethod
    def from_dict(
        cls, payload: Any, config: Optional[DetectionConfig] = None
    ) -> "ReviewState":
        """Parse and validate a persisted review payload at the trust boundary."""
        if not isinstance(payload, dict):
            raise ValueError("Review data must be a JSON object.")

        territories_raw = _parse_id_map(
            _require_field(payload, "territories"), "territories"
        )
        territories = {
            nucleus_id: _parse_review_points(points, f"territories[{nucleus_id}]")
            for nucleus_id, points in territories_raw.items()
        }

        locked_raw = _parse_id_map(
            _require_field(payload, "locked_nucleus_states"),
            "locked_nucleus_states",
        )
        locked_states: dict[
            int, tuple[Optional[str], Optional[str], bool, bool]
        ] = {}
        for nucleus_id, entry in locked_raw.items():
            label = f"locked_nucleus_states[{nucleus_id}]"
            entry = _parse_review_object(entry, label)
            border_state = _require_field(entry, "border_state", label)
            if border_state is not None and border_state not in _BORDER_STATES:
                raise ValueError(
                    f"Review '{label}.border_state' must be 'in', 'out', or null."
                )
            reason = _require_field(entry, "border_uncertain_reason", label)
            if reason is not None and (
                not isinstance(reason, str) or not reason
            ):
                raise ValueError(
                    f"Review '{label}.border_uncertain_reason' must be a "
                    "non-empty string or null."
                )
            membrane_unknown = _parse_review_bool(
                _require_field(entry, "membrane_unknown", label),
                f"{label}.membrane_unknown",
            )
            included = _parse_review_bool(
                _require_field(entry, "included", label),
                f"{label}.included",
            )
            locked_states[nucleus_id] = (
                border_state,
                reason,
                membrane_unknown,
                included,
            )

        pre_raw = _parse_id_map(
            _require_field(payload, "pre_discard_count_states"),
            "pre_discard_count_states",
        )
        pre_states: dict[int, Optional[str]] = {}
        for parasite_id, state in pre_raw.items():
            if state is not None and state not in _COUNT_STATES:
                raise ValueError(
                    "Review 'pre_discard_count_states"
                    f"[{parasite_id}]' has an invalid count state."
                )
            pre_states[parasite_id] = state

        next_nucleus = _parse_review_int(
            _require_field(payload, "next_nucleus_id"), "next_nucleus_id"
        )
        if next_nucleus < 1:
            raise ValueError("Review 'next_nucleus_id' must be >= 1.")
        next_parasite = _parse_review_int(
            _require_field(payload, "next_parasite_id"), "next_parasite_id"
        )
        if next_parasite < 1:
            raise ValueError("Review 'next_parasite_id' must be >= 1.")

        pending_raw = payload.get("pending_edits", 0)
        pending_edits = _parse_review_int(pending_raw, "pending_edits")
        if pending_edits < 0:
            raise ValueError("Review 'pending_edits' must be >= 0.")

        discarded_nuclei = _parse_id_list(payload, "discarded_nuclei")
        discarded_nucleus_runs = (
            _parse_discarded_nucleus_runs(
                payload["discarded_nucleus_runs"], discarded_nuclei
            )
            if "discarded_nucleus_runs" in payload
            else {}
        )
        moved_parasites = (
            _parse_id_list(payload, "moved_parasites")
            if "moved_parasites" in payload
            else set()
        )
        moved_parasite_origins = (
            _parse_moved_parasite_origins(payload["moved_parasite_origins"])
            if "moved_parasite_origins" in payload
            else {}
        )

        return cls(
            config=config if config is not None else DetectionConfig(),
            pending_edits=pending_edits,
            excluded_nuclei=_parse_id_list(payload, "excluded_nuclei"),
            discarded_nuclei=discarded_nuclei,
            discarded_nucleus_runs=discarded_nucleus_runs,
            discarded_parasites=_parse_id_list(payload, "discarded_parasites"),
            created_nuclei=_parse_id_list(payload, "created_nuclei"),
            created_parasites=_parse_id_list(payload, "created_parasites"),
            territories=territories,
            locked_nuclei=_parse_id_list(payload, "locked_nuclei"),
            geometry_locked_nuclei=_parse_id_list(
                payload, "geometry_locked_nuclei"
            ),
            locked_parasites=_parse_id_list(payload, "locked_parasites"),
            _next_nucleus_id=next_nucleus,
            _next_parasite_id=next_parasite,
            _unassigned_ids=_parse_id_list(payload, "unassigned_parasites"),
            _manual_kind_ids=_parse_id_list(payload, "manual_kind_parasites"),
            _explicit_owner_ids=_parse_id_list(
                payload, "explicit_owner_parasites"
            ),
            _moved_parasites=moved_parasites,
            _moved_parasite_origins=moved_parasite_origins,
            _locked_nucleus_state=locked_states,
            _pre_discard_count_state=pre_states,
        )

    def validate_against(self, result: Any) -> None:
        """Validate that every referenced ID exists in the loaded analysis result."""
        nucleus_ids = {int(nucleus.id) for nucleus in result.nuclei}
        nucleus_ids.update(int(b.id) for b in result.border_nuclei)
        parasite_ids = {int(p.id) for p in result.parasites}

        nucleus_refs = (
            ("excluded_nuclei", self.excluded_nuclei),
            ("discarded_nuclei", self.discarded_nuclei),
            ("created_nuclei", self.created_nuclei),
            ("locked_nuclei", self.locked_nuclei),
            ("geometry_locked_nuclei", self.geometry_locked_nuclei),
            ("territories", set(self.territories)),
            ("locked_nucleus_states", set(self._locked_nucleus_state)),
        )
        for label, ids in nucleus_refs:
            missing = sorted(ids - nucleus_ids)
            if missing:
                raise ValueError(
                    f"Review '{label}' references unknown nucleus ID(s): {missing}."
                )

        parasite_refs = (
            ("discarded_parasites", self.discarded_parasites),
            ("created_parasites", self.created_parasites),
            ("locked_parasites", self.locked_parasites),
            ("unassigned_parasites", self._unassigned_ids),
            ("manual_kind_parasites", self._manual_kind_ids),
            ("explicit_owner_parasites", self._explicit_owner_ids),
            ("moved_parasites", self._moved_parasites),
            ("moved_parasite_origins", set(self._moved_parasite_origins)),
            (
                "pre_discard_count_states",
                set(self._pre_discard_count_state),
            ),
        )
        for label, ids in parasite_refs:
            missing = sorted(ids - parasite_ids)
            if missing:
                raise ValueError(
                    f"Review '{label}' references unknown parasite ID(s): {missing}."
                )

        stray_locked = sorted(
            set(self._locked_nucleus_state) - self.locked_nuclei
        )
        if stray_locked:
            raise ValueError(
                "Review 'locked_nucleus_states' contains unlocked nucleus "
                f"ID(s): {stray_locked}."
            )
        stray_origins = sorted(
            set(self._moved_parasite_origins) - self._moved_parasites
        )
        if stray_origins:
            raise ValueError(
                "Review 'moved_parasite_origins' contains parasite ID(s) that "
                f"are not moved: {stray_origins}."
            )
        fake_origins = sorted(
            set(self._moved_parasite_origins) & self.created_parasites
        )
        if fake_origins:
            raise ValueError(
                "Review 'moved_parasite_origins' cannot contain created "
                f"parasite ID(s): {fake_origins}."
            )
        stray_discarded = sorted(
            set(self._pre_discard_count_state) - self.discarded_parasites
        )
        if stray_discarded:
            raise ValueError(
                "Review 'pre_discard_count_states' contains parasite ID(s) "
                f"that are not discarded: {stray_discarded}."
            )

        stray_archived = sorted(
            set(self.discarded_nucleus_runs) - self.discarded_nuclei
        )
        if stray_archived:
            raise ValueError(
                "Review 'discarded_nucleus_runs' contains nucleus ID(s) that "
                f"are not discarded: {stray_archived}."
            )
        shape = _shape(result)
        if self.discarded_nucleus_runs and shape is None:
            raise ValueError(
                "Review 'discarded_nucleus_runs' requires an image shape."
            )
        if shape is not None:
            height, width = shape
            for nucleus_id, runs in sorted(
                self.discarded_nucleus_runs.items()
            ):
                if not runs:
                    raise ValueError(
                        "Review 'discarded_nucleus_runs"
                        f"[{nucleus_id}]' must contain at least one run."
                    )
                for row, start, end in runs:
                    if not (
                        0 <= row < height and 0 <= start < end <= width
                    ):
                        raise ValueError(
                            "Review 'discarded_nucleus_runs"
                            f"[{nucleus_id}]' run ({row}, {start}, {end}) "
                            f"is outside the image ({height}, {width})."
                        )

        self.refresh_territories_needing_repair(result)
        if self.territories_needing_repair and int(self.pending_edits) < 1:
            # Legacy invalid polygons are excluded from relation calculations.
            # Request a lazy deterministic recalculation on load/export.
            self.pending_edits = 1

    # ------------------------------------------------------------------ lookups

    def _find_nucleus(self, result: Any, nucleus_id: int) -> NucleusDetection:
        for nucleus in result.nuclei:
            if int(nucleus.id) == int(nucleus_id):
                return nucleus
        for blocker in result.border_nuclei:
            if int(blocker.id) == int(nucleus_id):
                return blocker
        if int(nucleus_id) < 0:
            raise ValueError(f"Border blocker #{nucleus_id} not found.")
        raise ValueError(f"Nucleus #{nucleus_id} not found.")

    def _find_parasite(self, result: Any, parasite_id: int) -> ParasiteDetection:
        for parasite in result.parasites:
            if int(parasite.id) == int(parasite_id):
                return parasite
        raise ValueError(f"Parasite #{parasite_id} not found.")

    def _require_selection(
        self, result: Any, selection: Any, expected: Optional[str] = None
    ) -> tuple[str, int, Any]:
        kind, object_id = _parse_selection(selection)
        if expected is not None and kind != expected:
            if expected == "nucleus":
                raise ValueError("Select a nucleus.")
            raise ValueError("Select a parasite.")
        if kind == "nucleus":
            return kind, object_id, self._find_nucleus(result, object_id)
        return kind, object_id, self._find_parasite(result, object_id)

    def _parasite_locked(self, parasite: ParasiteDetection) -> bool:
        return (
            int(parasite.id) in self.locked_parasites
            or parasite.assigned_cell_id in self.locked_nuclei
        )

    def is_locked(self, selection: Any, result: Any) -> bool:
        """Return whether the selected object exists and is effectively locked."""
        try:
            kind, object_id = _parse_selection(selection)
        except ValueError:
            return False
        if kind == "nucleus":
            exists = any(int(n.id) == object_id for n in result.nuclei) or any(
                int(b.id) == object_id for b in result.border_nuclei
            )
            return exists and object_id in self.locked_nuclei
        parasite = next(
            (p for p in result.parasites if int(p.id) == object_id), None
        )
        if parasite is None:
            return False
        return object_id in self.locked_parasites or (
            parasite.assigned_cell_id in self.locked_nuclei
        )

    def is_geometry_locked(self, selection: Any, result: Any) -> bool:
        """Return whether the selected nucleus exists and has geometry locked.

        True for either a full nucleus lock or a geometry-only lock; parasite
        geometry is never locked by a nucleus lock.
        """
        try:
            kind, object_id = _parse_selection(selection)
        except ValueError:
            return False
        if kind != "nucleus":
            return False
        exists = any(int(n.id) == object_id for n in result.nuclei) or any(
            int(b.id) == object_id for b in result.border_nuclei
        )
        return exists and (
            object_id in self.locked_nuclei
            or object_id in self.geometry_locked_nuclei
        )

    def _nucleus_locked(self, nucleus_id: int) -> bool:
        return (
            int(nucleus_id) in self.locked_nuclei
            or int(nucleus_id) in self.geometry_locked_nuclei
        )

    def _peek_new_nucleus_id(self, result: Any) -> int:
        highest = max(
            (int(n.id) for n in result.nuclei if int(n.id) > 0), default=0
        )
        return max(int(self._next_nucleus_id), highest + 1)

    def _new_parasite_id(self, result: Any) -> int:
        highest = max(
            (int(p.id) for p in result.parasites if int(p.id) > 0), default=0
        )
        new_id = max(int(self._next_parasite_id), highest + 1)
        self._next_parasite_id = new_id + 1
        return new_id

    def _ensure_parasite_editable(
        self, parasite: ParasiteDetection, action: str
    ) -> None:
        if int(parasite.id) in self.discarded_parasites:
            raise ValueError(
                f"Restore the discarded parasite before {action}."
            )
        if self._parasite_locked(parasite):
            raise ValueError(
                f"The parasite is locked; unlock it with K before {action}."
            )

    def _ensure_nucleus_active(
        self, nucleus: NucleusDetection, action: str, *, check_locked: bool = True
    ) -> None:
        if int(nucleus.id) in self.discarded_nuclei:
            raise ValueError(f"Restore the discarded nucleus before {action}.")
        if check_locked and int(nucleus.id) in self.locked_nuclei:
            raise ValueError(
                f"The nucleus is locked; unlock it with K before {action}."
            )

    def _ensure_nucleus_geometry_editable(
        self, nucleus: NucleusDetection, action: str
    ) -> None:
        if int(nucleus.id) in self.discarded_nuclei:
            raise ValueError(f"Restore the discarded nucleus before {action}.")
        if self._nucleus_locked(int(nucleus.id)):
            raise ValueError(
                f"The nucleus is locked; unlock it with K before {action}."
            )

    # ------------------------------------------------------------- territories

    def _territory_other_active(
        self,
        crop_labels: np.ndarray,
        owner_id: int,
        ignored_discarded: set[int],
    ) -> np.ndarray:
        other = (crop_labels != 0) & (crop_labels != int(owner_id))
        if ignored_discarded:
            ignored = sorted(int(v) for v in ignored_discarded)
            other &= ~np.isin(crop_labels, ignored)
        return other

    def _validate_territory_polygon(
        self,
        labels: np.ndarray,
        owner_id: int,
        points: list[tuple[float, float]],
        ignored_discarded: set[int],
    ) -> None:
        owner = int(owner_id)
        if owner < 0:
            raise ValueError(
                "Border blockers do not support an estimated territory; "
                "they are not accepted nuclei."
            )
        raster = _rasterize_polygon_crop(points, labels.shape)
        if raster is None:
            raise ValueError(
                f"The estimated territory must contain the whole nucleus "
                f"#{owner}; the polygon does not overlap its nucleus."
            )
        mask, x0, y0 = raster
        owner_mask = labels == owner
        total_owner = int(np.count_nonzero(owner_mask))
        if total_owner == 0:
            raise ValueError(
                f"Nucleus #{owner} has no pixels in the label map; its "
                "estimated territory cannot be valid."
            )
        inside = int(
            np.count_nonzero(
                owner_mask[y0 : y0 + mask.shape[0], x0 : x0 + mask.shape[1]]
                & mask
            )
        )
        if inside != total_owner:
            raise ValueError(
                f"The estimated territory must contain the whole nucleus "
                f"#{owner}; expand it to enclose every nucleus pixel."
            )
        crop_labels = labels[y0 : y0 + mask.shape[0], x0 : x0 + mask.shape[1]]
        other = self._territory_other_active(crop_labels, owner, ignored_discarded)
        if bool(np.any(mask & other)):
            raise ValueError(
                f"The estimated territory of nucleus #{owner} cannot include "
                "pixels of another active nucleus or border blocker."
            )

    def validate_nucleus_territories(
        self,
        labels: np.ndarray,
        nucleus_id: int,
        *,
        restoring: bool = False,
    ) -> None:
        """Validate topology after an edited nucleus contour/add/restore.

        Enforces that an active territory still contains the entire positive
        mask of its nucleus and no other active label (including excluded
        nuclei and border blockers), and that the edited nucleus does not
        intrude into another active territory.  Raw labels belonging to
        discarded nuclei are ignored, except the restored nucleus itself when
        ``restoring`` is true.  Suspended invalid legacy territories and
        territories of discarded owners do not participate in unrelated
        checks.  Raises ``ValueError`` with a readable reason; never mutates.
        """
        if not self.territories:
            return
        owner = int(nucleus_id)
        own_points = self.territories.get(owner)
        if own_points is not None and (
            restoring
            or (
                owner not in self.discarded_nuclei
                and owner not in self.territories_needing_repair
            )
        ):
            ignored = self.discarded_nuclei - {owner} if restoring else self.discarded_nuclei
            self._validate_territory_polygon(labels, owner, own_points, ignored)
        for other, points in sorted(self.territories.items()):
            if (
                other == owner
                or other <= 0
                or other in self.discarded_nuclei
                or other in self.territories_needing_repair
            ):
                continue
            raster = _rasterize_polygon_crop(points, labels.shape)
            if raster is None:
                continue
            mask, x0, y0 = raster
            crop = labels[y0 : y0 + mask.shape[0], x0 : x0 + mask.shape[1]]
            if np.any((crop == owner) & mask):
                raise ValueError(
                    f"Nucleus #{owner} would intrude into the estimated "
                    f"territory of nucleus #{other}."
                )

    def refresh_territories_needing_repair(self, result: Any) -> set[int]:
        """Derive suspended active territories that fail the topology gate.

        Geometry is preserved in ``territories``; the returned IDs are excluded
        from association and ordinary topology checks until edited/deleted.
        Discarded owners are suspended separately and never flagged here.
        """
        if not self.territories:
            self.territories_needing_repair.clear()
            return self.territories_needing_repair
        labels = result.ensure_nuclei_labels(self.config)
        arr = np.asarray(labels) if labels is not None else None
        active_nuclei = {
            int(nucleus.id)
            for nucleus in result.nuclei
            if int(nucleus.id) not in self.discarded_nuclei
        }
        ignored = {int(v) for v in self.discarded_nuclei}
        flagged: set[int] = set()
        for owner_id, points in sorted(self.territories.items()):
            owner = int(owner_id)
            if owner in self.discarded_nuclei:
                continue
            if (
                owner not in active_nuclei
                or arr is None
                or arr.ndim != 2
            ):
                flagged.add(owner)
                continue
            try:
                self._validate_territory_polygon(arr, owner, points, ignored)
            except ValueError:
                flagged.add(owner)
        self.territories_needing_repair = flagged
        return flagged

    # --------------------------------------------------------------- commands

    def apply(
        self,
        result: Any,
        command: str,
        selection: Any,
        payload: Any = None,
    ) -> bool:
        """Apply one human command to a result; return True iff something changed.

        This method does not run association or refresh counts.  Hosts call
        :meth:`update_stats` for immediate derived counts and :meth:`recalculate`
        for full deterministic re-association.  Guarded/invalid operations raise
        ``ValueError`` with a user-readable English message.
        """
        name = str(command or "")
        if name == "draw_nucleus":
            return self._draw_nucleus(result, payload)
        if name in _ADD_KINDS:
            return self._add_parasite(result, _ADD_KINDS[name], payload)
        if name == "draw_territory":
            return self._draw_territory(result, selection, payload)
        if name == "delete_territory":
            return self._delete_territory(result, selection)
        if name == "move_parasite":
            return self._move_parasite(result, selection, payload)
        if name in _RECLASSIFY_KINDS:
            return self._reclassify(result, selection, _RECLASSIFY_KINDS[name])
        if name == "assign":
            return self._assign(result, selection, payload)
        if name == "unassign":
            return self._unassign(result, selection)
        if name == "exclude":
            return self._exclude(result, selection)
        if name == "discard":
            return self._discard(result, selection)
        if name == "delete":
            return self._delete(result, selection)
        if name == "lock":
            return self._lock(result, selection)
        if name == "lock_geometry":
            return self._lock_geometry(result, selection)
        raise ValueError(f"Unknown review command: {name}")

    def copy_active_nuclei_labels(self, labels: np.ndarray) -> np.ndarray:
        """Return a private int32 label copy with all discarded IDs cleared."""
        copied = np.asarray(labels, dtype=np.int32).copy()
        if self.discarded_nuclei:
            discarded = tuple(int(v) for v in self.discarded_nuclei)
            copied[np.isin(copied, discarded)] = 0
        return copied

    def commit_nuclei_labels(self, result: Any, labels: np.ndarray) -> None:
        """Archive original discarded footprints, then replace the result labels."""
        previous = getattr(result, "nuclei_labels", None)
        if previous is not None:
            previous_labels = np.asarray(previous)
            for nucleus_id in sorted(
                int(v) for v in self.discarded_nuclei
            ):
                if nucleus_id in self.discarded_nucleus_runs:
                    continue
                mask = previous_labels == nucleus_id
                if not bool(mask.any()):
                    continue
                self.discarded_nucleus_runs[nucleus_id] = _mask_to_runs(mask)
        result.nuclei_labels = labels

    def discarded_nucleus_mask(
        self, nucleus_id: int
    ) -> Optional[tuple[np.ndarray, int, int]]:
        """Return (cropped binary uint8 mask, x0, y0) for an archived nucleus."""
        runs = self.discarded_nucleus_runs.get(int(nucleus_id))
        if not runs:
            return None
        y0 = min(row for row, _, _ in runs)
        y1 = max(row for row, _, _ in runs)
        x0 = min(start for _, start, _ in runs)
        x1 = max(end for _, _, end in runs)
        mask = np.zeros((y1 - y0 + 1, x1 - x0), dtype=np.uint8)
        for row, start, end in runs:
            mask[row - y0, start - x0 : end - x0] = 1
        return mask, x0, y0

    def _draw_nucleus(self, result: Any, payload: Any) -> bool:
        points = _normalize_points(payload, "nucleus")
        shape = _shape(result)
        if shape is None:
            raise ValueError("No image is loaded to draw the nucleus.")
        height, width = shape
        previous_labels = result.nuclei_labels
        original = result.ensure_nuclei_labels(self.config)
        if original is None:
            raise ValueError("No image is loaded to draw the nucleus.")
        labels = self.copy_active_nuclei_labels(original)
        polygon_mask = np.zeros(shape, dtype=np.uint8)
        fixed = np.rint(np.asarray(points, dtype=np.float64) * 256.0).astype(np.int32)
        cv2.fillPoly(polygon_mask, [fixed.reshape(-1, 1, 2)], 1, shift=8)
        # Preserve every pixel already owned by a neighbor nucleus or blocker.
        free = (polygon_mask != 0) & (labels == 0)
        ys, xs = np.nonzero(free)
        if xs.size == 0:
            raise ValueError(
                "The new nucleus has no free pixels that do not overlap another object."
            )
        props = regionprops(free.astype(np.uint8))
        if not props:
            raise ValueError("The new nucleus has no valid mask.")
        largest = max(props, key=lambda item: int(item.area))
        area = int(xs.size)
        center_x = float(xs.mean())
        center_y = float(ys.mean())
        radius = float(math.sqrt(area / math.pi))
        solidity = float(largest.solidity)
        touches = bool(
            np.any((ys == 0) | (ys == height - 1) | (xs == 0) | (xs == width - 1))
        )
        nucleus_id = self._peek_new_nucleus_id(result)
        labels[free] = nucleus_id
        # Reject before touching the result, ID watermark, or model.
        try:
            self.validate_nucleus_territories(labels, nucleus_id)
        except ValueError:
            if result.nuclei_labels is not previous_labels:
                result.nuclei_labels = previous_labels
            raise
        self._next_nucleus_id = nucleus_id + 1
        nucleus = NucleusDetection(
            id=nucleus_id,
            x=center_x,
            y=center_y,
            area=area,
            equiv_radius=radius,
            solidity=solidity,
            mean_intensity=0.0,
            touches_border=touches,
            manual=True,
            border_state="in",
            contour_xy=list(points),
        )
        result.nuclei.append(nucleus)
        self.commit_nuclei_labels(result, labels)
        self.created_nuclei.add(nucleus_id)
        return True

    def _add_parasite(self, result: Any, kind: str, payload: Any) -> bool:
        x, y = _normalize_point(payload)
        parasite_id = self._new_parasite_id(result)
        parasite = ParasiteDetection(
            id=parasite_id,
            x=x,
            y=y,
            kind=kind,  # type: ignore[arg-type]
            core_area=0,
            peak_intensity=0.0,
            tail_length=0.0,
            aspect_ratio=1.0,
            solidity=1.0,
            assigned_cell_id=None,
            manual=True,
        )
        self._manual_kind_ids.add(parasite_id)
        result.parasites.append(parasite)
        self.created_parasites.add(parasite_id)
        return True

    def _draw_territory(
        self, result: Any, selection: Any, payload: Any
    ) -> bool:
        _, nucleus_id, nucleus = self._require_selection(result, selection, "nucleus")
        if nucleus_id < 0:
            raise ValueError(
                "Border blockers do not support an estimated territory; "
                "they are not accepted nuclei."
            )
        self._ensure_nucleus_geometry_editable(nucleus, "drawing its territory")
        points = _normalize_points(payload, "territory")
        previous_labels = result.nuclei_labels
        labels = result.ensure_nuclei_labels(self.config)
        if labels is None:
            raise ValueError("No image is loaded to draw the territory.")
        arr = np.asarray(labels)
        if arr.ndim != 2:
            raise ValueError("No valid label map is loaded to draw the territory.")
        ignored = {int(v) for v in self.discarded_nuclei}
        try:
            self._validate_territory_polygon(
                arr, int(nucleus_id), points, ignored
            )
        except ValueError:
            if result.nuclei_labels is not previous_labels:
                result.nuclei_labels = previous_labels
            raise
        existing = self.territories.get(nucleus_id)
        if existing == points:
            if nucleus_id in self.territories_needing_repair:
                self.territories_needing_repair.discard(nucleus_id)
                return True
            if result.nuclei_labels is not previous_labels:
                result.nuclei_labels = previous_labels
            return False
        self.territories[nucleus_id] = list(points)
        self.territories_needing_repair.discard(nucleus_id)
        return True

    def _delete_territory(self, result: Any, selection: Any) -> bool:
        """Delete one owner's estimated territory without touching the nucleus.

        A suspended territory belonging to a discarded nucleus may be deleted
        so a restore conflict cannot become permanent; geometry/full locks
        still guard the owner.
        """
        _, nucleus_id, _ = self._require_selection(result, selection, "nucleus")
        had_territory = nucleus_id in self.territories
        had_flag = nucleus_id in self.territories_needing_repair
        if nucleus_id < 0 and not (had_territory or had_flag):
            raise ValueError(
                "Border blockers do not support an estimated territory; "
                "they are not accepted nuclei."
            )
        if self._nucleus_locked(int(nucleus_id)):
            raise ValueError(
                "The nucleus is locked; unlock it with K before deleting "
                "its estimated territory."
            )
        if not had_territory and not had_flag:
            return False
        self.territories.pop(nucleus_id, None)
        self.territories_needing_repair.discard(nucleus_id)
        return True

    def _move_parasite(
        self, result: Any, selection: Any, payload: Any
    ) -> bool:
        _, _, parasite = self._require_selection(result, selection, "parasite")
        self._ensure_parasite_editable(parasite, "moving it")
        x, y = _normalize_point(payload)
        if float(parasite.x) == x and float(parasite.y) == y:
            return False
        parasite_id = int(parasite.id)
        if (
            parasite_id not in self.created_parasites
            and parasite_id not in self._moved_parasites
        ):
            self._moved_parasite_origins[parasite_id] = (
                float(parasite.x),
                float(parasite.y),
            )
        parasite.x = x
        parasite.y = y
        self._moved_parasites.add(parasite_id)
        return True

    def _reclassify(self, result: Any, selection: Any, kind: str) -> bool:
        _, parasite_id, parasite = self._require_selection(
            result, selection, "parasite"
        )
        self._ensure_parasite_editable(parasite, "reclassifying it")
        before = (
            parasite.kind,
            bool(parasite.manual),
            parasite.assigned_cell_id,
            parasite.count_state,
            bool(parasite.membrane_unknown),
            parasite.border_uncertain_reason,
            parasite_id in self._unassigned_ids,
            parasite_id in self._explicit_owner_ids,
            parasite_id in self._manual_kind_ids,
        )
        if kind in ("trypomastigote", "extracellular"):
            parasite.kind = kind  # type: ignore[assignment]
            parasite.assigned_cell_id = None
            self._unassigned_ids.discard(parasite_id)
            self._explicit_owner_ids.discard(parasite_id)
            parasite.count_state = None
            parasite.manual = True
        else:
            had_manual = bool(parasite.manual)
            parasite.kind = "amastigote"
            self._unassigned_ids.discard(parasite_id)
            if parasite.assigned_cell_id is not None:
                valid_owners = {int(n.id) for n in result.nuclei}
                valid_owners.update(int(b.id) for b in result.border_nuclei)
                if parasite.assigned_cell_id not in valid_owners:
                    parasite.assigned_cell_id = None
            # A kind-only edit does not turn an automatic owner into a pin.
            parasite.manual = bool(
                had_manual or parasite.assigned_cell_id is None
            )
            if parasite.count_state in ("excluded_manual", "unassigned_manual"):
                parasite.count_state = None
        self._manual_kind_ids.add(parasite_id)
        parasite.membrane_unknown = False
        parasite.border_uncertain_reason = None
        after = (
            parasite.kind,
            bool(parasite.manual),
            parasite.assigned_cell_id,
            parasite.count_state,
            bool(parasite.membrane_unknown),
            parasite.border_uncertain_reason,
            parasite_id in self._unassigned_ids,
            parasite_id in self._explicit_owner_ids,
            parasite_id in self._manual_kind_ids,
        )
        return before != after

    def _assign(self, result: Any, selection: Any, payload: Any) -> bool:
        _, parasite_id, parasite = self._require_selection(
            result, selection, "parasite"
        )
        self._ensure_parasite_editable(parasite, "assigning it")
        if parasite.kind != "amastigote":
            raise ValueError("Only amastigotes can be assigned.")
        owner_id = _owner_id(payload)
        if owner_id < 0:
            owner = next(
                (b for b in result.border_nuclei if int(b.id) == owner_id), None
            )
            if owner is None:
                raise ValueError("Select a valid target nucleus.")
            if (
                float(owner.area) < self.config.border_blocker_min_area
                or float(owner.solidity) < self.config.nuclei_min_solidity
            ):
                raise ValueError(
                    "The border blocker does not meet production eligibility "
                    "to be a host."
                )
        else:
            owner = next(
                (n for n in result.nuclei if int(n.id) == owner_id), None
            )
            if owner is None:
                raise ValueError("Select a valid target nucleus.")
        if owner_id in self.discarded_nuclei:
            raise ValueError("The target nucleus is discarded.")
        if owner_id in self.locked_nuclei:
            raise ValueError("The target nucleus is locked.")
        changed = (
            parasite.assigned_cell_id != owner_id
            or not parasite.manual
            or parasite_id in self._unassigned_ids
            or parasite.count_state is not None
            or bool(parasite.membrane_unknown)
            or parasite.border_uncertain_reason is not None
            or parasite_id not in self._explicit_owner_ids
            or parasite_id not in self._manual_kind_ids
        )
        parasite.assigned_cell_id = owner_id
        parasite.manual = True
        self._unassigned_ids.discard(parasite_id)
        self._explicit_owner_ids.add(parasite_id)
        self._manual_kind_ids.add(parasite_id)
        parasite.count_state = None
        parasite.membrane_unknown = False
        parasite.border_uncertain_reason = None
        return changed

    def _unassign(self, result: Any, selection: Any) -> bool:
        _, parasite_id, parasite = self._require_selection(
            result, selection, "parasite"
        )
        self._ensure_parasite_editable(parasite, "unassigning it")
        if parasite.kind != "amastigote":
            raise ValueError("Only amastigotes can be unassigned.")
        changed = (
            parasite.assigned_cell_id is not None
            or not parasite.manual
            or parasite_id not in self._unassigned_ids
            or parasite.count_state != "unassigned_manual"
            or bool(parasite.membrane_unknown)
            or parasite.border_uncertain_reason is not None
            or parasite_id in self._explicit_owner_ids
            or parasite_id not in self._manual_kind_ids
        )
        parasite.assigned_cell_id = None
        parasite.manual = True
        self._unassigned_ids.add(parasite_id)
        self._explicit_owner_ids.discard(parasite_id)
        self._manual_kind_ids.add(parasite_id)
        parasite.count_state = "unassigned_manual"
        parasite.membrane_unknown = False
        parasite.border_uncertain_reason = None
        return changed

    def _exclude(self, result: Any, selection: Any) -> bool:
        _, nucleus_id, nucleus = self._require_selection(
            result, selection, "nucleus"
        )
        self._ensure_nucleus_active(nucleus, "changing its inclusion")
        if nucleus_id in self.excluded_nuclei:
            self.excluded_nuclei.remove(nucleus_id)
        else:
            self.excluded_nuclei.add(nucleus_id)
        return True

    def _discard(self, result: Any, selection: Any) -> bool:
        kind, object_id, target = self._require_selection(result, selection)
        if kind == "nucleus":
            if object_id in self.discarded_nuclei:
                archived = self.discarded_nucleus_runs.get(object_id)
                original = result.ensure_nuclei_labels(self.config)
                candidate: Optional[np.ndarray] = None
                if archived:
                    if original is not None:
                        labels = self.copy_active_nuclei_labels(original)
                        mask_info = self.discarded_nucleus_mask(object_id)
                        if mask_info is not None:
                            mask, x0, y0 = mask_info
                            height, width = labels.shape
                            if (
                                y0 + mask.shape[0] > height
                                or x0 + mask.shape[1] > width
                            ):
                                raise ValueError(
                                    "Review 'discarded_nucleus_runs' footprint "
                                    "does not fit the current image."
                                )
                            region = labels[
                                y0 : y0 + mask.shape[0],
                                x0 : x0 + mask.shape[1],
                            ]
                            if np.any((mask != 0) & (region != 0)):
                                raise ValueError(
                                    "Cannot restore the discarded nucleus: its "
                                    "archived pixels overlap active label pixels. "
                                    "Discard or delete the overlapping "
                                    "replacement nucleus first, or Undo."
                                )
                            region[mask != 0] = object_id
                            candidate = labels
                    elif object_id in self.territories:
                        raise ValueError(
                            "No image is loaded to validate the restored "
                            "estimated territory."
                        )
                elif original is not None:
                    # Legacy raw restore: expose the still-stored raw label
                    # footprint only if topology permits it.
                    labels = self.copy_active_nuclei_labels(original)
                    raw_owner = np.asarray(original) == int(object_id)
                    labels[raw_owner] = int(object_id)
                    candidate = labels
                elif object_id in self.territories:
                    raise ValueError(
                        "No image is loaded to validate the restored "
                        "estimated territory."
                    )
                if candidate is not None:
                    self.validate_nucleus_territories(
                        candidate, int(object_id), restoring=True
                    )
                if archived and candidate is not None:
                    self.commit_nuclei_labels(result, candidate)
                self.discarded_nucleus_runs.pop(object_id, None)
                self.discarded_nuclei.remove(object_id)
                self.territories_needing_repair.discard(object_id)
                return True
            self._ensure_nucleus_geometry_editable(target, "discarding it")
            for parasite in result.parasites:
                if parasite.assigned_cell_id == object_id and self.is_locked(
                    ("parasite", int(parasite.id)), result
                ):
                    raise ValueError(
                        "The nucleus has locked parasites; "
                        "unlock them with K before discarding it."
                    )
            self.discarded_nuclei.add(object_id)
            # Territory geometry stays saved with the same owner but is
            # suspended; active repair flags only describe active owners.
            self.territories_needing_repair.discard(object_id)
            # Discard retains the nucleus for restore, but fully removes it from
            # association.  Automatic owner links are released and stay
            # relinkable; explicit links (including manual owners from legacy
            # sessions) keep their owner ID and become valid again on restore.
            for parasite in result.parasites:
                if (
                    parasite.assigned_cell_id == object_id
                    and int(parasite.id) not in self.discarded_parasites
                ):
                    if int(parasite.id) in self._explicit_owner_ids:
                        if parasite.kind == "amastigote":
                            parasite.count_state = None
                            parasite.membrane_unknown = False
                            parasite.border_uncertain_reason = None
                        continue
                    parasite.assigned_cell_id = None
                    if parasite.kind == "amastigote":
                        parasite.count_state = None
                        parasite.membrane_unknown = False
                        parasite.border_uncertain_reason = None
            return True

        parasite_id = object_id
        if parasite_id in self.discarded_parasites:
            self.discarded_parasites.remove(parasite_id)
            previous = self._pre_discard_count_state.pop(parasite_id, _MISSING)
            target.count_state = (
                None if previous is _MISSING else previous  # type: ignore[assignment]
            )
            return True
        self._ensure_parasite_editable(target, "discarding it")
        self.discarded_parasites.add(parasite_id)
        self._pre_discard_count_state[parasite_id] = target.count_state
        # Keep kind and assigned_cell_id intact for a faithful restore, but
        # remove the parasite from all counts without reclassifying it.
        target.count_state = "excluded_manual"
        target.membrane_unknown = False
        target.border_uncertain_reason = None
        return True

    def _delete(self, result: Any, selection: Any) -> bool:
        kind, object_id, target = self._require_selection(result, selection)
        if kind == "nucleus":
            if self._nucleus_locked(object_id):
                raise ValueError(
                    "The nucleus is locked; unlock it with K before deleting it."
                )
            if any(p.assigned_cell_id == object_id for p in result.parasites):
                raise ValueError(
                    "The nucleus has associated parasites; discard it to "
                    "release them or delete the parasites first."
                )
            if object_id not in self.created_nuclei:
                raise ValueError(
                    "Only nuclei you created can be deleted; discard imported "
                    "or detected nuclei instead."
                )
            if target in result.border_nuclei:
                result.border_nuclei.remove(target)
            else:
                result.nuclei.remove(target)
            if result.nuclei_labels is not None:
                labels = np.asarray(result.nuclei_labels, dtype=np.int32).copy()
                labels[labels == object_id] = 0
                result.nuclei_labels = labels
            self.excluded_nuclei.discard(object_id)
            self.discarded_nuclei.discard(object_id)
            self.discarded_nucleus_runs.pop(object_id, None)
            self.locked_nuclei.discard(object_id)
            self.geometry_locked_nuclei.discard(object_id)
            self._locked_nucleus_state.pop(object_id, None)
            self.territories.pop(object_id, None)
            self.territories_needing_repair.discard(object_id)
            self.created_nuclei.discard(object_id)
            return True

        if self._parasite_locked(target):
            raise ValueError(
                "The parasite is locked; unlock it with K before deleting it."
            )
        if object_id not in self.created_parasites:
            raise ValueError(
                "Only parasites you created can be deleted; discard imported "
                "or detected parasites instead."
            )
        result.parasites.remove(target)
        self.discarded_parasites.discard(object_id)
        self.locked_parasites.discard(object_id)
        self._unassigned_ids.discard(object_id)
        self._manual_kind_ids.discard(object_id)
        self._explicit_owner_ids.discard(object_id)
        self._moved_parasites.discard(object_id)
        self._moved_parasite_origins.pop(object_id, None)
        self._pre_discard_count_state.pop(object_id, None)
        self.created_parasites.discard(object_id)
        return True

    def _lock(self, result: Any, selection: Any) -> bool:
        kind, object_id, target = self._require_selection(result, selection)
        if kind == "nucleus":
            if object_id in self.discarded_nuclei:
                raise ValueError(
                    "Restore the discarded nucleus before locking or unlocking it."
                )
            if object_id in self.locked_nuclei:
                self.locked_nuclei.remove(object_id)
                self._locked_nucleus_state.pop(object_id, None)
                return True
            included = (
                object_id not in self.excluded_nuclei
                and effective_border_state(target) != "out"
            )
            self._locked_nucleus_state[object_id] = (
                target.border_state,
                target.border_uncertain_reason,
                bool(target.membrane_unknown),
                bool(included),
            )
            self.locked_nuclei.add(object_id)
            return True

        parasite_id = object_id
        if parasite_id in self.discarded_parasites:
            raise ValueError(
                "Restore the discarded parasite before locking or unlocking it."
            )
        host_locked = target.assigned_cell_id in self.locked_nuclei
        if parasite_id in self.locked_parasites:
            if host_locked:
                raise ValueError(
                    "The parasite is locked by its host nucleus; "
                    "unlock the nucleus first."
                )
            self.locked_parasites.remove(parasite_id)
            return True
        if host_locked:
            raise ValueError(
                "The parasite is already locked by its host nucleus."
            )
        self.locked_parasites.add(parasite_id)
        return True

    def _lock_geometry(self, result: Any, selection: Any) -> bool:
        """Toggle a nucleus geometry-only lock (CH1) without touching full locks."""
        _, object_id, _ = self._require_selection(result, selection, "nucleus")
        if object_id in self.discarded_nuclei:
            raise ValueError(
                "Restore the discarded nucleus before locking or unlocking it."
            )
        if object_id in self.geometry_locked_nuclei:
            self.geometry_locked_nuclei.remove(object_id)
        else:
            self.geometry_locked_nuclei.add(object_id)
        return True

    # ------------------------------------------------------------- derived state

    def _locked_inclusion(self, nucleus: NucleusDetection) -> bool:
        frozen = self._locked_nucleus_state.get(int(nucleus.id))
        if frozen is not None:
            return bool(frozen[3])
        return effective_border_state(nucleus) != "out"

    def _refresh_count_states(self, result: Any) -> None:
        nuclei_by_id = {int(n.id): n for n in result.nuclei}
        blockers_by_id = {int(b.id): b for b in result.border_nuclei}

        def set_normal(parasite: ParasiteDetection) -> None:
            parasite.count_state = None
            parasite.membrane_unknown = False
            parasite.border_uncertain_reason = None

        def set_excluded_manual(parasite: ParasiteDetection) -> None:
            parasite.count_state = "excluded_manual"
            parasite.membrane_unknown = False
            parasite.border_uncertain_reason = None

        def set_unassigned(parasite: ParasiteDetection) -> None:
            parasite.count_state = "unassigned_manual"
            parasite.membrane_unknown = False
            parasite.border_uncertain_reason = None

        for parasite in result.parasites:
            parasite_id = int(parasite.id)
            if parasite_id in self.discarded_parasites:
                set_excluded_manual(parasite)
                continue
            if parasite.kind != "amastigote":
                set_normal(parasite)
                continue
            if parasite_id in self._unassigned_ids:
                set_unassigned(parasite)
                continue

            owner_id = parasite.assigned_cell_id
            if owner_id is None:
                set_unassigned(parasite)
                continue
            if owner_id in self.discarded_nuclei:
                set_unassigned(parasite)
                continue
            if owner_id in self.excluded_nuclei:
                set_excluded_manual(parasite)
                continue

            owner_nucleus = nuclei_by_id.get(owner_id)
            if owner_id in self.locked_nuclei:
                frozen = self._locked_nucleus_state.get(owner_id)
                included = (
                    bool(frozen[3]) if frozen is not None else False
                )
                if included:
                    set_normal(parasite)
                else:
                    parasite.count_state = "excluded_border"
                    if frozen is not None:
                        parasite.border_uncertain_reason = frozen[1]
                        parasite.membrane_unknown = bool(frozen[2])
                    else:
                        parasite.membrane_unknown = bool(result.membrane_unknown)
                        parasite.border_uncertain_reason = (
                            BORDER_UNCERTAIN_REASON
                            if result.membrane_unknown
                            else None
                        )
                continue

            owner_blocker = blockers_by_id.get(owner_id)
            if owner_blocker is not None:
                if effective_border_state(owner_blocker) == "out":
                    parasite.count_state = "excluded_border"
                    parasite.membrane_unknown = bool(result.membrane_unknown)
                    parasite.border_uncertain_reason = (
                        BORDER_UNCERTAIN_REASON if result.membrane_unknown else None
                    )
                else:
                    set_normal(parasite)
                continue

            if owner_nucleus is None:
                set_unassigned(parasite)
                continue
            if owner_id in self.excluded_nuclei:
                set_excluded_manual(parasite)
                continue
            if effective_border_state(owner_nucleus) == "out":
                parasite.count_state = "excluded_border"
                parasite.membrane_unknown = bool(result.membrane_unknown)
                parasite.border_uncertain_reason = (
                    BORDER_UNCERTAIN_REASON if result.membrane_unknown else None
                )
            else:
                set_normal(parasite)

    def _compute_authoritative_stats(self, result: Any):
        shadow_nuclei: list[NucleusDetection] = []
        for nucleus in result.nuclei:
            nucleus_id = int(nucleus.id)
            if nucleus_id in self.discarded_nuclei:
                continue
            if nucleus_id in self.excluded_nuclei:
                continue
            clone = copy.copy(nucleus)
            if nucleus_id in self.locked_nuclei:
                clone.border_state = (
                    "in" if self._locked_inclusion(nucleus) else "out"
                )
            else:
                clone.border_state = effective_border_state(nucleus)
            shadow_nuclei.append(clone)

        shadow_borders: list[NucleusDetection] = []
        for blocker in result.border_nuclei:
            blocker_id = int(blocker.id)
            if blocker_id in self.discarded_nuclei:
                continue
            if blocker_id in self.excluded_nuclei:
                continue
            clone = copy.copy(blocker)
            if blocker_id in self.locked_nuclei:
                clone.border_state = (
                    "in" if self._locked_inclusion(blocker) else "out"
                )
            else:
                clone.border_state = effective_border_state(blocker)
            shadow_borders.append(clone)

        shadow_parasites: list[ParasiteDetection] = []
        for parasite in result.parasites:
            parasite_id = int(parasite.id)
            if parasite_id in self.discarded_parasites:
                continue
            if parasite.count_state in ("excluded_manual", "unassigned_manual"):
                continue
            if parasite.kind == "amastigote":
                owner = parasite.assigned_cell_id
                if owner is None:
                    continue
                if owner in self.excluded_nuclei or owner in self.discarded_nuclei:
                    continue
            shadow_parasites.append(parasite)

        stats = compute_stats(
            shadow_nuclei,
            shadow_parasites,
            border_nuclei=shadow_borders,
        )
        result.stats = stats
        return stats

    def update_stats(self, result: Any):
        """Refresh derived parasite count states and authoritative stats only.

        Border states and assignments are not recomputed here.  Excluded and
        discarded objects never collapse into the extracellular class.
        """
        self._refresh_count_states(result)
        return self._compute_authoritative_stats(result)

    # -------------------------------------------------------------- association

    def _association_labels(
        self, result: Any, config: DetectionConfig, shape: Optional[tuple[int, int]]
    ) -> Optional[np.ndarray]:
        if result.nuclei_labels is not None:
            labels = self.copy_active_nuclei_labels(result.nuclei_labels)
        elif shape is not None:
            raster = rasterize_nuclei_labels(
                result.nuclei, result.border_nuclei, shape, config
            )
            if raster is None:
                return None
            labels = self.copy_active_nuclei_labels(raster)
        else:
            return None

        active_ids = {
            int(n.id)
            for n in result.nuclei
            if int(n.id) not in self.discarded_nuclei
        }
        # Territories are estimated association geometry, never measured
        # membranes: paint them only onto a private association label copy and
        # never overwrite other nuclei/blocker pixels.  Deterministic owner
        # order resolves background overlaps; invalid legacy territories and
        # territories of discarded owners stay suspended.
        for raw_id, points in sorted(
            self.territories.items(), key=lambda item: int(item[0])
        ):
            nucleus_id = int(raw_id)
            if (
                nucleus_id not in active_ids
                or nucleus_id in self.territories_needing_repair
                or len(points) < 3
            ):
                continue
            raster = _rasterize_polygon_crop(points, labels.shape)
            if raster is None:
                continue
            territory_mask, x0, y0 = raster
            if not bool(np.any(territory_mask)):
                continue
            region = labels[
                y0 : y0 + territory_mask.shape[0],
                x0 : x0 + territory_mask.shape[1],
            ]
            claim = territory_mask & (
                (region == 0) | (region == nucleus_id)
            )
            region[claim] = nucleus_id
        return labels

    def recalculate(
        self,
        result: Any,
        config: Optional[DetectionConfig] = None,
        *,
        parasite_ids: Optional[set[int]] = None,
        border_ids: Optional[set[int]] = None,
    ):
        """Deterministically re-associate non-locked parts and refresh counts.

        Locked nuclei have closed ownership membership, frozen geometry-derived
        border inclusion, and cannot acquire new parasites (including border
        cells being auto-included).  Explicit manual kinds/owners, explicit
        unassign, exclusions/discards and territories survive every call.

        When ``parasite_ids`` is supplied, association still runs over the
        whole field for context, but only those parasites are written back and
        shared diagnostics, nucleus border flags, config and pending count stay
        untouched.  ``border_ids`` lets a regional merge derive border fields
        for newly added nuclei/blockers only.
        """
        cfg = config or self.config or DetectionConfig()
        writeback_ids = parasite_ids
        border_write_ids = border_ids if writeback_ids is not None else None
        if writeback_ids is None:
            self.config = copy.deepcopy(cfg)
        shape = _shape(result)
        discarded_nuclei = set(self.discarded_nuclei)
        discarded_parasites = set(self.discarded_parasites)
        locked_nuclei = set(self.locked_nuclei)
        locked_parasites = set(self.locked_parasites)

        active_nuclei = [
            n for n in result.nuclei if int(n.id) not in discarded_nuclei
        ]
        active_parasites = [
            p for p in result.parasites if int(p.id) not in discarded_parasites
        ]
        orig_parasites = {int(p.id): p for p in active_parasites}
        orig_manual = {int(p.id): bool(p.manual) for p in active_parasites}
        # An existing manual owner link from the input/previous edit is an
        # explicit pin; auto-selected owners are written back with manual=False.
        explicit_owner_ids = set(self._explicit_owner_ids) | {
            int(p.id)
            for p in active_parasites
            if bool(p.manual)
            and p.assigned_cell_id is not None
            and int(p.id) not in self._unassigned_ids
        }

        explicit_unassigned = {
            int(p.id)
            for p in active_parasites
            if p.kind == "amastigote" and int(p.id) in self._unassigned_ids
        }
        locked_unassigned = {
            int(p.id)
            for p in active_parasites
            if p.kind == "amastigote"
            and p.assigned_cell_id is None
            and int(p.id) in locked_parasites
        }
        # Explicit editor links to a temporarily discarded host keep their
        # owner ID and are skipped during association and writeback until the
        # host is restored.
        explicit_discarded_host = {
            int(p.id)
            for p in active_parasites
            if int(p.id) in self._explicit_owner_ids
            and p.assigned_cell_id in discarded_nuclei
        }
        excluded_from_association = (
            explicit_unassigned | locked_unassigned | explicit_discarded_host
        )

        association_labels = self._association_labels(result, cfg, shape)
        work_nuclei = [copy.deepcopy(n) for n in active_nuclei]
        for nucleus in work_nuclei:
            nucleus.contour_xy = None
        work_borders = [
            copy.deepcopy(b)
            for b in result.border_nuclei
            if int(b.id) not in discarded_nuclei
        ]
        for blocker in work_borders:
            blocker.contour_xy = None
        work_parasites = [
            copy.deepcopy(p)
            for p in active_parasites
            if int(p.id) not in excluded_from_association
        ]

        forced_manual_ids: set[int] = set()
        for work in work_parasites:
            original = orig_parasites[int(work.id)]
            frozen_member = original.assigned_cell_id in locked_nuclei
            frozen_parasite = int(work.id) in locked_parasites
            explicit_owner = int(work.id) in explicit_owner_ids
            if frozen_member or frozen_parasite or explicit_owner:
                work.manual = True
                forced_manual_ids.add(int(work.id))

        # First pass identifies auto parasites that would newly enter a locked
        # nucleus.  A second pass computes the final deterministic border/R_mem
        # state after those parasites are redirected to unlocked hosts.
        _, diag = associate_parasites_to_cells(
            work_nuclei,
            work_parasites,
            cfg,
            nuclei_labels=association_labels,
            border_nuclei=work_borders,
            return_diagnostics=True,
            image_shape=shape,
        )

        stolen = [
            work
            for work in work_parasites
            if work.assigned_cell_id in locked_nuclei
            and not (
                orig_parasites[int(work.id)].assigned_cell_id
                == work.assigned_cell_id
                and int(work.id) not in explicit_unassigned
                and orig_parasites[int(work.id)].assigned_cell_id in locked_nuclei
            )
        ]
        manual_after_redirection: dict[int, bool] = {}
        if stolen:
            unlocked_nuclei = [
                copy.deepcopy(n)
                for n in active_nuclei
                if int(n.id) not in locked_nuclei
            ]
            for nucleus in unlocked_nuclei:
                nucleus.contour_xy = None
            unlocked_borders = [
                copy.deepcopy(b)
                for b in result.border_nuclei
                if int(b.id) not in locked_nuclei
                and int(b.id) not in discarded_nuclei
            ]
            for blocker in unlocked_borders:
                blocker.contour_xy = None
            unlocked_labels: Optional[np.ndarray]
            if association_labels is not None:
                unlocked_labels = association_labels.copy()
                for nucleus_id in locked_nuclei:
                    unlocked_labels[unlocked_labels == int(nucleus_id)] = 0
            else:
                unlocked_labels = None
            associate_parasites_to_cells(
                unlocked_nuclei,
                stolen,
                cfg,
                nuclei_labels=unlocked_labels,
                border_nuclei=unlocked_borders,
                image_shape=shape,
            )
            for work in stolen:
                manual_after_redirection[int(work.id)] = bool(work.manual)
                # Preserve the redirected owner/kind on the final full pass.
                work.manual = True
            _, diag = associate_parasites_to_cells(
                work_nuclei,
                work_parasites,
                cfg,
                nuclei_labels=association_labels,
                border_nuclei=work_borders,
                return_diagnostics=True,
                image_shape=shape,
            )

        # Locked membership is closed: restore any member that production
        # association dropped or redirected (for example after R_mem changes).
        for work in work_parasites:
            original = orig_parasites[int(work.id)]
            if original.assigned_cell_id in locked_nuclei:
                work.kind = original.kind
                work.assigned_cell_id = original.assigned_cell_id
                work.manual = True

        # A manually chosen kind is preserved even when production demotes an
        # ownerless amastigote to extracellular; only explicit owners pin links.
        for work in work_parasites:
            parasite_id = int(work.id)
            if parasite_id not in self._manual_kind_ids:
                continue
            original = orig_parasites[parasite_id]
            work.kind = original.kind
            if original.kind != "amastigote":
                work.assigned_cell_id = None

        # Derived border fields mirror production association, but locked
        # nuclei keep their frozen border fields/inclusion.  Scoped association
        # leaves shared field diagnostics and kept nucleus border flags
        # untouched; a regional merge may derive fields for newly added IDs.
        if writeback_ids is None or border_write_ids is not None:
            if shape is not None:
                height, width = shape
                for nucleus in result.nuclei:
                    nucleus_id = int(nucleus.id)
                    if (
                        writeback_ids is not None
                        and nucleus_id not in border_write_ids
                    ):
                        continue
                    if nucleus_id in discarded_nuclei or nucleus_id in locked_nuclei:
                        continue
                    edge = _edge_distance(
                        float(nucleus.x), float(nucleus.y), width, height
                    )
                    nucleus.border_state = "in" if edge >= diag.r_mem_px else "out"
                    nucleus.membrane_unknown = bool(diag.membrane_unknown)
                    nucleus.border_uncertain_reason = (
                        BORDER_UNCERTAIN_REASON
                        if diag.membrane_unknown and nucleus.border_state == "out"
                        else None
                    )
                for blocker in result.border_nuclei:
                    blocker_id = int(blocker.id)
                    if (
                        writeback_ids is not None
                        and blocker_id not in border_write_ids
                    ):
                        continue
                    if (
                        blocker_id in discarded_nuclei
                        or blocker_id in locked_nuclei
                    ):
                        continue
                    edge = _edge_distance(
                        float(blocker.x), float(blocker.y), width, height
                    )
                    blocker.border_state = "in" if edge >= diag.r_mem_px else "out"
                    blocker.membrane_unknown = bool(diag.membrane_unknown)
                    blocker.border_uncertain_reason = (
                        BORDER_UNCERTAIN_REASON
                        if diag.membrane_unknown and blocker.border_state == "out"
                        else None
                    )
            else:
                for nucleus in result.nuclei:
                    nucleus_id = int(nucleus.id)
                    if (
                        writeback_ids is not None
                        and nucleus_id not in border_write_ids
                    ):
                        continue
                    if (
                        nucleus_id in discarded_nuclei
                        or nucleus_id in locked_nuclei
                    ):
                        continue
                    nucleus.border_state = "in"
                    nucleus.membrane_unknown = False
                    nucleus.border_uncertain_reason = None
                for blocker in result.border_nuclei:
                    blocker_id = int(blocker.id)
                    if (
                        writeback_ids is not None
                        and blocker_id not in border_write_ids
                    ):
                        continue
                    if (
                        blocker_id in discarded_nuclei
                        or blocker_id in locked_nuclei
                    ):
                        continue
                    blocker.border_state = "out"
                    blocker.membrane_unknown = False
                    blocker.border_uncertain_reason = None

        if writeback_ids is None:
            result.r_mem_px = float(diag.r_mem_px)
            result.reference_info = dict(diag.reference_info)
            result.border_eval_state = str(diag.border_eval_state)
            result.membrane_unknown = bool(diag.membrane_unknown)
            result.border_warning = diag.border_warning

        work_by_id = {int(p.id): p for p in work_parasites}
        for parasite in result.parasites:
            parasite_id = int(parasite.id)
            if parasite_id in discarded_parasites:
                continue
            if writeback_ids is not None and parasite_id not in writeback_ids:
                continue
            if parasite_id in explicit_unassigned:
                parasite.assigned_cell_id = None
                parasite.kind = "amastigote"
                continue
            if parasite_id in locked_unassigned:
                continue
            work = work_by_id.get(parasite_id)
            if work is None:
                continue
            parasite.kind = work.kind
            parasite.assigned_cell_id = work.assigned_cell_id
            parasite.distance_to_nucleus = work.distance_to_nucleus
            if parasite_id in manual_after_redirection:
                parasite.manual = manual_after_redirection[parasite_id]
            elif parasite_id in forced_manual_ids:
                parasite.manual = orig_manual[parasite_id]
            else:
                parasite.manual = bool(work.manual)
            parasite.count_state = work.count_state
            parasite.membrane_unknown = work.membrane_unknown
            parasite.border_uncertain_reason = work.border_uncertain_reason

        stats = self.update_stats(result)
        if writeback_ids is None:
            self.pending_edits = 0
        return stats

    def is_empty(self) -> bool:
        """Return True when this review state holds no decisions or watermarks."""
        return self == ReviewState(config=copy.deepcopy(self.config))

    def _protected_parasite_ids(self, result: Any) -> set[int]:
        """IDs of parasites backed by locks or any human edit."""
        protected: set[int] = set()
        for parasite in result.parasites:
            pid = int(parasite.id)
            if (
                pid in self.locked_parasites
                or parasite.assigned_cell_id in self.locked_nuclei
                or pid in self.created_parasites
                or pid in self.discarded_parasites
                or pid in self._manual_kind_ids
                or pid in self._explicit_owner_ids
                or pid in self._unassigned_ids
                or pid in self._moved_parasites
                or bool(parasite.manual)
            ):
                protected.add(pid)
        return protected

    def _protected_nucleus_ids(self, result: Any) -> set[int]:
        """IDs of nuclei/border blockers backed by locks, edits, or pinned hosts."""
        protected: set[int] = set()
        pinned_hosts: set[int] = set()
        for parasite in result.parasites:
            pid = int(parasite.id)
            owner = parasite.assigned_cell_id
            if owner is None:
                continue
            if (
                pid in self._explicit_owner_ids
                or pid in self.locked_parasites
                or pid in self.discarded_parasites
                or int(owner) in self.locked_nuclei
                or (bool(parasite.manual) and pid not in self._unassigned_ids)
            ):
                pinned_hosts.add(int(owner))

        for nucleus in (*result.nuclei, *result.border_nuclei):
            nid = int(nucleus.id)
            if (
                nid in self.locked_nuclei
                or nid in self.geometry_locked_nuclei
                or nid in self.created_nuclei
                or nid in self.excluded_nuclei
                or nid in self.discarded_nuclei
                or nid in self.territories
                or nid in pinned_hosts
                or bool(nucleus.manual)
                or nucleus.contour_xy is not None
            ):
                protected.add(nid)
        return protected

    def _active_valid_territory_mask(
        self, shape: tuple[int, int]
    ) -> Optional[np.ndarray]:
        """Boolean union mask of active, valid estimated territories."""
        mask: Optional[np.ndarray] = None
        for owner_id, points in self.territories.items():
            if (
                owner_id in self.discarded_nuclei
                or owner_id in self.territories_needing_repair
            ):
                continue
            raster = _rasterize_polygon_crop(points, shape)
            if raster is None:
                continue
            crop, x0, y0 = raster
            if mask is None:
                mask = np.zeros(shape, dtype=bool)
            mask[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] |= crop
        return mask

    def _merge_ch1(
        self,
        result: Any,
        old_cfg: DetectionConfig,
        new_cfg: DetectionConfig,
        fresh_nuclei: list[NucleusDetection],
        fresh_border_nuclei: list[NucleusDetection],
        fresh_nuclei_labels: Optional[np.ndarray],
        image_shape: Optional[tuple[int, int]],
        region: Optional[np.ndarray] = None,
    ) -> None:
        protected_ids = self._protected_nucleus_ids(result)
        had_decisions = not self.is_empty()
        if image_shape is not None:
            result.image_height = int(image_shape[0])
            result.image_width = int(image_shape[1])

        if not protected_ids and region is None:
            result.nuclei = [copy.deepcopy(n) for n in fresh_nuclei]
            result.border_nuclei = [copy.deepcopy(b) for b in fresh_border_nuclei]
            result.nuclei_labels = (
                np.asarray(fresh_nuclei_labels, dtype=np.int32).copy()
                if fresh_nuclei_labels is not None
                else None
            )
            if had_decisions:
                highest = max(
                    (int(n.id) for n in result.nuclei if int(n.id) > 0), default=0
                )
                self._next_nucleus_id = max(int(self._next_nucleus_id), highest + 1)
            valid_ids = {int(n.id) for n in result.nuclei} | {
                int(b.id) for b in result.border_nuclei
            }
            for parasite in result.parasites:
                if (
                    parasite.assigned_cell_id is not None
                    and int(parasite.assigned_cell_id) not in valid_ids
                ):
                    parasite.assigned_cell_id = None
            return

        old_labels = result.ensure_nuclei_labels(old_cfg)
        if fresh_nuclei_labels is not None:
            fresh_labels = np.asarray(fresh_nuclei_labels, dtype=np.int32)
            shape = (int(fresh_labels.shape[0]), int(fresh_labels.shape[1]))
        elif image_shape is not None:
            shape = (int(image_shape[0]), int(image_shape[1]))
            fresh_labels = rasterize_nuclei_labels(
                fresh_nuclei, fresh_border_nuclei, shape, new_cfg
            )
            if fresh_labels is None:
                fresh_labels = np.zeros(shape, dtype=np.int32)
        elif old_labels is not None:
            shape = (int(old_labels.shape[0]), int(old_labels.shape[1]))
            fresh_labels = rasterize_nuclei_labels(
                fresh_nuclei, fresh_border_nuclei, shape, new_cfg
            )
            if fresh_labels is None:
                fresh_labels = np.zeros(shape, dtype=np.int32)
        else:
            raise ValueError("Cannot merge CH1 detections without an image shape.")

        if old_labels is not None and old_labels.shape != shape:
            raise ValueError(
                f"Re-detected CH1 shape {shape} does not match existing field shape {old_labels.shape}."
            )

        height, width = shape
        merged_labels = np.zeros(shape, dtype=np.int32)
        protected_mask = np.zeros(shape, dtype=bool)

        if region is not None:
            if region.shape != shape:
                raise ValueError(
                    f"Redetection region shape {region.shape} does not match "
                    f"image shape {shape}."
                )
            # Selection is center-based, matching canvas lasso selection:
            # objects centered outside the region stay untouched in full, while
            # selected objects centered inside are replaced even when the
            # lasso boundary cuts their existing mask or an outside parasite
            # links to them.  Manual/explicit host pins are already protected
            # by _protected_nucleus_ids; automatic outside links are rebound
            # to matching replacement objects below instead of blocking
            # redetection of the selected host.
            for existing in (*result.nuclei, *result.border_nuclei):
                if not _center_in_region(
                    region,
                    float(existing.x),
                    float(existing.y),
                    height,
                    width,
                ):
                    protected_ids.add(int(existing.id))

        kept_nuclei = [
            copy.deepcopy(n) for n in result.nuclei if int(n.id) in protected_ids
        ]
        kept_borders = [
            copy.deepcopy(b)
            for b in result.border_nuclei
            if int(b.id) in protected_ids
        ]

        # Seed kept masks if the legacy result lacked a cached label map.
        if old_labels is None:
            old_labels = rasterize_nuclei_labels(
                kept_nuclei, kept_borders, shape, old_cfg
            )

        linked_removed_hosts: set[int] = set()
        if region is not None:
            existing_ids = {
                int(obj.id) for obj in (*result.nuclei, *result.border_nuclei)
            }
            linked_removed_hosts = {
                int(parasite.assigned_cell_id)
                for parasite in result.parasites
                if parasite.assigned_cell_id is not None
                and int(parasite.assigned_cell_id) in existing_ids
                and int(parasite.assigned_cell_id) not in protected_ids
            }
        old_host_counts: dict[int, int] = {}
        if linked_removed_hosts and old_labels is not None:
            old_label_values, old_label_counts = np.unique(
                old_labels, return_counts=True
            )
            old_host_counts = {
                int(value): int(count)
                for value, count in zip(old_label_values, old_label_counts)
                if int(value) in linked_removed_hosts
            }
        best_host_matches: dict[int, tuple[float, int]] = {}

        def _track_host_rebind(mask: np.ndarray, new_id: int) -> None:
            if not old_host_counts or old_labels is None:
                return
            values, counts = np.unique(old_labels[mask], return_counts=True)
            new_total = int(np.count_nonzero(mask))
            for value, count in zip(values.tolist(), counts.tolist()):
                old_id = int(value)
                old_total = old_host_counts.get(old_id)
                if old_total is None:
                    continue
                overlap = int(count)
                denom = min(old_total, new_total)
                ratio = overlap / float(max(denom, 1))
                if ratio > best_host_matches.get(old_id, (0.0, -1))[0]:
                    best_host_matches[old_id] = (ratio, int(new_id))

        # Copy active protected masks first, preserving exact IDs and footprints.
        if old_labels is not None:
            for nid in sorted(protected_ids - self.discarded_nuclei):
                mask = old_labels == nid
                if np.any(mask):
                    merged_labels[mask] = nid
                    protected_mask |= mask
        # Suppress fresh re-detection over discarded footprints and preserve
        # unarchived discarded masks so Restore still recovers exact pixels.
        for nid in sorted(protected_ids & self.discarded_nuclei):
            archived = self.discarded_nucleus_mask(nid)
            if archived is not None:
                crop, x0, y0 = archived
                y1 = min(height, y0 + crop.shape[0])
                x1 = min(width, x0 + crop.shape[1])
                if y1 > y0 and x1 > x0:
                    protected_mask[y0:y1, x0:x1] |= (
                        crop[: y1 - y0, : x1 - x0] != 0
                    )
            elif old_labels is not None:
                dmask = old_labels == nid
                if np.any(dmask):
                    protected_mask |= dmask
                    merged_labels[dmask & (merged_labels == 0)] = nid
        territory_mask = self._active_valid_territory_mask(shape)
        next_pos_id = max(
            int(self._next_nucleus_id),
            max((int(n.id) for n in result.nuclei if int(n.id) > 0), default=0) + 1,
        )
        next_neg_id = (
            min((int(b.id) for b in result.border_nuclei if int(b.id) < 0), default=0) - 1
        )
        dilate_kernel = np.ones((3, 3), dtype=np.uint8)

        def _candidate_mask(cand: NucleusDetection) -> Optional[np.ndarray]:
            cx = int(round(float(cand.x)))
            cy = int(round(float(cand.y)))
            if region is not None and not (
                0 <= cy < height
                and 0 <= cx < width
                and bool(region[cy, cx])
            ):
                return None
            if 0 <= cy < height and 0 <= cx < width and protected_mask[cy, cx]:
                return None
            fmask = fresh_labels == int(cand.id)
            total_px = int(np.count_nonzero(fmask))
            if total_px == 0:
                return None
            overlap_px = int(np.count_nonzero(fmask & protected_mask))
            if overlap_px / float(total_px) >= 0.25:
                return None
            clipped = fmask & (merged_labels == 0) & (~protected_mask)
            if not np.any(clipped):
                return None
            # Keep only the largest connected component after clipping.
            num_cc, cc_map = cv2.connectedComponents(
                clipped.astype(np.uint8), connectivity=8
            )
            if num_cc > 2:
                counts = np.bincount(cc_map.ravel())
                counts[0] = 0
                clipped = cc_map == int(np.argmax(counts))
            if territory_mask is not None and np.any(clipped & territory_mask):
                return None
            return clipped

        added_nuclei: list[NucleusDetection] = []
        min_interior_area = int(new_cfg.nuclei_min_area)
        max_interior_area = int(new_cfg.nuclei_max_area)
        min_solidity = float(new_cfg.nuclei_min_solidity)
        for cand in fresh_nuclei:
            clipped = _candidate_mask(cand)
            if clipped is None:
                continue
            ys, xs = np.nonzero(clipped)
            area = int(xs.size)
            if area < min_interior_area or area > max_interior_area:
                continue
            x, y = float(xs.mean()), float(ys.mean())
            if not _center_in_region(region, x, y, height, width):
                continue
            binary = clipped.astype(np.uint8)
            solidity = float(regionprops(binary)[0].solidity)
            if solidity < min_solidity:
                continue
            fresh_copy = copy.deepcopy(cand)
            fresh_copy.id = next_pos_id
            next_pos_id += 1
            fresh_copy.x, fresh_copy.y = x, y
            fresh_copy.area = area
            fresh_copy.equiv_radius = float(math.sqrt(area / math.pi))
            fresh_copy.solidity = solidity
            fresh_copy.contour_xy = None
            fresh_copy.manual = False
            merged_labels[clipped] = fresh_copy.id
            _track_host_rebind(clipped, fresh_copy.id)
            added_nuclei.append(fresh_copy)

        added_borders: list[NucleusDetection] = []
        for cand in fresh_border_nuclei:
            clipped = _candidate_mask(cand)
            if clipped is None:
                continue
            ys, xs = np.nonzero(clipped)
            area = int(xs.size)
            if area < int(new_cfg.border_blocker_min_area):
                continue
            x, y = float(xs.mean()), float(ys.mean())
            if not _center_in_region(region, x, y, height, width):
                continue
            binary = clipped.astype(np.uint8)
            solidity = float(regionprops(binary)[0].solidity)
            if solidity < float(new_cfg.nuclei_min_solidity):
                continue
            # Production association groups 8-adjacent negative labels together.
            adjacent = cv2.dilate(binary, dilate_kernel)
            if np.any((adjacent != 0) & (merged_labels < 0)):
                continue
            fresh_copy = copy.deepcopy(cand)
            fresh_copy.id = next_neg_id
            next_neg_id -= 1
            fresh_copy.x, fresh_copy.y = x, y
            fresh_copy.area = area
            fresh_copy.equiv_radius = float(
                min(math.sqrt(area / math.pi), float(new_cfg.border_blocker_max_radius_px))
            )
            fresh_copy.solidity = solidity
            fresh_copy.contour_xy = None
            fresh_copy.manual = False
            merged_labels[clipped] = fresh_copy.id
            _track_host_rebind(clipped, fresh_copy.id)
            added_borders.append(fresh_copy)

        result.nuclei = kept_nuclei + added_nuclei
        result.border_nuclei = kept_borders + added_borders
        result.nuclei_labels = merged_labels
        self._next_nucleus_id = max(int(self._next_nucleus_id), next_pos_id)

        host_rebind = {
            old_id: new_id
            for old_id, (ratio, new_id) in best_host_matches.items()
            if ratio >= 0.5
        }
        if host_rebind:
            for parasite in result.parasites:
                owner = parasite.assigned_cell_id
                if owner is not None and int(owner) in host_rebind:
                    parasite.assigned_cell_id = host_rebind[int(owner)]

        # Clear stale automatic owner references to replaced unprotected nuclei.
        valid_ids = {int(n.id) for n in result.nuclei} | {
            int(b.id) for b in result.border_nuclei
        }
        for parasite in result.parasites:
            if (
                parasite.assigned_cell_id is not None
                and int(parasite.assigned_cell_id) not in valid_ids
            ):
                parasite.assigned_cell_id = None
        self.refresh_territories_needing_repair(result)

    def _merge_ch2(
        self,
        result: Any,
        new_cfg: DetectionConfig,
        fresh_parasites: list[ParasiteDetection],
        region: Optional[np.ndarray] = None,
    ) -> None:
        protected_ids = self._protected_parasite_ids(result)
        had_decisions = not self.is_empty()
        height = width = 0
        if region is not None:
            shape = _shape(result)
            if shape is None:
                shape = (int(region.shape[0]), int(region.shape[1]))
            if region.shape != shape:
                raise ValueError(
                    f"Redetection region shape {region.shape} does not match "
                    f"image shape {shape}."
                )
            height, width = shape
            for parasite in result.parasites:
                if not _center_in_region(
                    region,
                    float(parasite.x),
                    float(parasite.y),
                    height,
                    width,
                ):
                    protected_ids.add(int(parasite.id))
        if not protected_ids and region is None:
            result.parasites = [copy.deepcopy(p) for p in fresh_parasites]
            if had_decisions:
                highest = max(
                    (int(p.id) for p in result.parasites if int(p.id) > 0), default=0
                )
                self._next_parasite_id = max(int(self._next_parasite_id), highest + 1)
            return

        kept_parasites = [
            copy.deepcopy(p) for p in result.parasites if int(p.id) in protected_ids
        ]
        dedup_targets: list[tuple[float, float, float]] = []
        for kp in kept_parasites:
            radius = min(
                16.0,
                max(
                    float(new_cfg.parasite_split_min_distance),
                    math.sqrt(max(float(kp.core_area), 1.0) / math.pi) + 2.0,
                    6.0,
                ),
            )
            dedup_targets.append((float(kp.x), float(kp.y), radius))
            origin = self._moved_parasite_origins.get(int(kp.id))
            if origin is not None:
                dedup_targets.append((float(origin[0]), float(origin[1]), radius))
        next_pid = max(
            int(self._next_parasite_id),
            max((int(p.id) for p in result.parasites if int(p.id) > 0), default=0) + 1,
        )
        added_parasites: list[ParasiteDetection] = []
        for cand in fresh_parasites:
            fx, fy = float(cand.x), float(cand.y)
            if region is not None and not _center_in_region(
                region, fx, fy, height, width
            ):
                continue
            if any(
                math.hypot(fx - kx, fy - ky) <= radius
                for kx, ky, radius in dedup_targets
            ):
                continue
            fresh_copy = copy.deepcopy(cand)
            fresh_copy.id = next_pid
            next_pid += 1
            fresh_copy.assigned_cell_id = None
            fresh_copy.manual = False
            added_parasites.append(fresh_copy)

        result.parasites = kept_parasites + added_parasites
        self._next_parasite_id = max(int(self._next_parasite_id), next_pid)

    def merge_redetection(
        self,
        result: Any,
        config: DetectionConfig,
        *,
        fresh_nuclei: Optional[list[NucleusDetection]] = None,
        fresh_border_nuclei: Optional[list[NucleusDetection]] = None,
        fresh_nuclei_labels: Optional[np.ndarray] = None,
        fresh_parasites: Optional[list[ParasiteDetection]] = None,
        image_shape: Optional[tuple[int, int]] = None,
        region: Optional[np.ndarray] = None,
    ):
        """Merge fresh CH1/CH2 detections while preserving locks and human edits.

        Any stage passed as ``None`` is left untouched.  When ``region`` is a
        boolean image-shape mask, existing objects centered outside it stay
        protected, fresh objects must be centered inside it (selected CH1
        objects keep their full fresh mask), and only regional parasites are
        re-associated.  Always finishes with deterministic :meth:`recalculate`
        and :meth:`validate_against`.
        """
        if region is not None:
            if (
                not isinstance(region, np.ndarray)
                or region.dtype != np.bool_
                or region.ndim != 2
            ):
                raise ValueError(
                    "Redetection region must be a 2D boolean numpy mask."
                )
            shape_candidates: list[tuple[int, int]] = []
            if image_shape is not None:
                shape_candidates.append((int(image_shape[0]), int(image_shape[1])))
            existing_shape = _shape(result)
            if existing_shape is not None:
                shape_candidates.append(existing_shape)
            if fresh_nuclei_labels is not None:
                labels_array = np.asarray(fresh_nuclei_labels)
                if labels_array.ndim == 2:
                    shape_candidates.append(
                        (int(labels_array.shape[0]), int(labels_array.shape[1]))
                    )
            if not shape_candidates:
                raise ValueError(
                    "Cannot merge a redetection region without an image shape."
                )
            for candidate in shape_candidates:
                if tuple(region.shape) != candidate:
                    raise ValueError(
                        f"Redetection region shape {region.shape} does not match "
                        f"image shape {candidate}."
                    )
        old_cfg = copy.deepcopy(self.config)
        new_cfg = copy.deepcopy(config)
        added_nucleus_ids: set[int] = set()
        if fresh_nuclei is not None:
            if region is not None:
                before_nucleus_ids = {
                    int(n.id) for n in (*result.nuclei, *result.border_nuclei)
                }
            self._merge_ch1(
                result,
                old_cfg,
                new_cfg,
                fresh_nuclei,
                list(fresh_border_nuclei or []),
                fresh_nuclei_labels,
                image_shape,
                region,
            )
            if region is not None:
                added_nucleus_ids = {
                    int(n.id) for n in (*result.nuclei, *result.border_nuclei)
                } - before_nucleus_ids
        if fresh_parasites is not None:
            self._merge_ch2(result, new_cfg, fresh_parasites, region)
        if image_shape is not None and (
            int(getattr(result, "image_height", 0) or 0) <= 0
            or int(getattr(result, "image_width", 0) or 0) <= 0
        ):
            result.image_height = int(image_shape[0])
            result.image_width = int(image_shape[1])
        if region is not None:
            shape = _shape(result)
            if shape is None:
                raise ValueError(
                    "Cannot merge a redetection region without an image shape."
                )
            height, width = shape
            regional_ids = {
                int(parasite.id)
                for parasite in result.parasites
                if _center_in_region(
                    region,
                    float(parasite.x),
                    float(parasite.y),
                    height,
                    width,
                )
            }
            stats = self.recalculate(
                result,
                new_cfg,
                parasite_ids=regional_ids,
                border_ids=added_nucleus_ids,
            )
        else:
            stats = self.recalculate(result, new_cfg)
        self.validate_against(result)
        return stats
