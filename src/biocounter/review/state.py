"""Per-image review state shared by the production review editor and session storage.

The module owns human review flags, manual geometry edits, and deterministic
derived counts for one image.  The association code is reused read-only;
``result.host_labels`` is never modified in place (draw/delete replace it
with a fresh copy).
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, field, fields as dataclass_fields
import math
from typing import Any, Optional

import cv2
import numpy as np
from skimage.measure import regionprops

from ..core.api import (
    AssociationResult,
    ConfigValues,
    FieldStats,
    Geometry,
    HostDetectionResult,
    LinkAnchor,
    HostObject,
    LoadedField,
    StageDiagnostics,
    TargetClassificationResult,
    TargetObject,
    center_in_region,
    distance_to_host_boundary,
    edge_distance,
    effective_border_state,
    field_shape,
    rasterize_nuclei_labels,
    rasterize_polygon_crop,
)
from .contracts import ReviewProfile, class_spec_for
from .merge import MergeMixin
from .session import (
    apply_association_diagnostics,
    association_value,
    ensure_result_host_labels,
)

_SELECTION_KINDS = ("nucleus", "parasite")
_MISSING = object()


def _policy_hook(profile: Any, name: str, default: Any = None) -> Any:
    policy = getattr(profile, "review_policy", None)
    hook = getattr(policy, name, None) if policy is not None else None
    return hook if callable(hook) else default


def _migrate_legacy_review_payload(payload: dict, profile: Any) -> dict:
    hook = _policy_hook(profile, "migrate_legacy_review_payload")
    if hook is not None:
        return hook(dict(payload))
    return payload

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


def _parse_discarded_host_runs(
    value: Any, discarded_ids: set[int]
) -> dict[int, tuple[tuple[int, int, int], ...]]:
    raw = _parse_id_map(value, "discarded_host_runs")
    parsed: dict[int, tuple[tuple[int, int, int], ...]] = {}
    for nucleus_id, entries in raw.items():
        label = f"discarded_host_runs[{nucleus_id}]"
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
            "Review 'discarded_host_runs' contains host ID(s) that are not "
            f"discarded: {stray}."
        )
    return parsed


def _parse_moved_target_origins(
    value: Any,
) -> dict[int, tuple[float, float]]:
    raw = _parse_id_map(value, "moved_target_origins")
    parsed: dict[int, tuple[float, float]] = {}
    for parasite_id, point in raw.items():
        label = f"moved_target_origins[{parasite_id}]"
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

def _canonicalize_split_families(
    families: list[list[list[int]]],
) -> list[list[list[int]]]:
    """Return canonical sorted disjoint split families.

    A family is >=2 parts from splitting a cluster, or one part of >=2 members:
    a cluster joined by hand.
    """
    seen: set[int] = set()
    canonical: list[list[list[int]]] = []
    for family in families:
        parts: list[list[int]] = []
        for part in family:
            unique_ids = sorted({int(v) for v in part if int(v) not in seen})
            if unique_ids:
                seen.update(unique_ids)
                parts.append(unique_ids)
        if len(parts) >= 2 or (parts and len(parts[0]) >= 2):
            parts.sort(key=lambda p: p[0])
            canonical.append(parts)
    canonical.sort(key=lambda f: f[0][0])
    return canonical


def _parse_split_families(value: Any) -> list[list[list[int]]]:
    """Strictly validate persisted ``split_families`` payload."""
    if not isinstance(value, list):
        raise ValueError("Review 'split_families' must be a list of families.")
    seen: set[int] = set()
    families: list[list[list[int]]] = []
    for fam_idx, raw_family in enumerate(value):
        if not isinstance(raw_family, list) or not raw_family:
            raise ValueError(
                f"Review 'split_families[{fam_idx}]' must be a non-empty list of parts."
            )
        parts: list[list[int]] = []
        for part_idx, raw_part in enumerate(raw_family):
            label = f"split_families[{fam_idx}][{part_idx}]"
            if not isinstance(raw_part, list) or not raw_part:
                raise ValueError(
                    f"Review '{label}' must be a non-empty list of target IDs."
                )
            part_ids: list[int] = []
            part_seen: set[int] = set()
            for item in raw_part:
                tid = _parse_review_int(item, label)
                if tid in part_seen:
                    raise ValueError(
                        f"Review '{label}' contains duplicate target ID {tid}."
                    )
                if tid in seen:
                    raise ValueError(
                        f"Review 'split_families' contains target ID {tid} in multiple parts/families."
                    )
                part_seen.add(tid)
                seen.add(tid)
                part_ids.append(tid)
            parts.append(sorted(part_ids))
        if len(parts) == 1 and len(parts[0]) < 2:
            raise ValueError(
                f"Review 'split_families[{fam_idx}]' needs 2 parts or 2 members."
            )
        parts.sort(key=lambda p: p[0])
        families.append(parts)
    families.sort(key=lambda f: f[0][0])
    return families


def _normalize_target_id_selection(selected_ids: Any) -> list[int]:
    """Normalize a single selection, target ID, or iterable of them to sorted ints."""
    if selected_ids is None:
        return []
    items: list[Any]
    if isinstance(selected_ids, int) and not isinstance(selected_ids, bool):
        items = [selected_ids]
    elif (
        isinstance(selected_ids, tuple)
        and len(selected_ids) == 2
        and isinstance(selected_ids[0], str)
    ):
        items = [selected_ids]
    else:
        items = list(selected_ids)
    ids: set[int] = set()
    for item in items:
        if isinstance(item, int) and not isinstance(item, bool):
            ids.add(int(item))
        elif (
            isinstance(item, tuple)
            and len(item) == 2
            and item[0] in ("parasite", "target")
        ):
            ids.add(int(item[1]))
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            raise ValueError("Split/merge only supports target selections.")
        else:
            raise ValueError("Invalid target selection for split/merge.")
    return sorted(ids)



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
    if kind in ("host", "nucleus"):
        kind = "nucleus"
    elif kind in ("target", "parasite"):
        kind = "parasite"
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
            and payload[0] in ("host", "nucleus")
            and not isinstance(payload[1], bool)
            and isinstance(payload[1], (int, np.integer))
        ):
            value = payload[1]
        else:
            raise ValueError("Select a valid target nucleus.")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("Select a valid target nucleus.")
    return int(value)


@dataclass
class ReviewState(MergeMixin):
    """Review flags, manual overrides and derived statistics for one image."""

    def __post_init__(self) -> None:
        if getattr(self.profile, "review_policy", None) is None:
            raise ValueError("ReviewState requires a profile with a review_policy.")

    def _resolve_config(
        self, config: Optional[ConfigValues], result: Any = None
    ) -> ConfigValues:
        if config is not None:
            return config
        applied = getattr(result, "applied_config", None) if result is not None else None
        if applied is not None:
            return applied  # type: ignore[return-value]
        hook = _policy_hook(self.profile, "resolve_config")
        if hook is not None:
            return hook(None)
        return ConfigValues.defaults(self.profile.config_schema)

    def _policy(self) -> Any:
        return self.profile.review_policy

    def _validate_drawn_host(
        self, host: HostObject, result: Any, config: ConfigValues
    ) -> None:
        hook = _policy_hook(self.profile, "validate_drawn_host")
        if hook is not None and not hook(host, result, config):
            raise ValueError(
                "The drawn host does not meet the profile's eligibility rules."
            )

    def _can_assign_host(
        self, host: HostObject, target: TargetObject, result: Any, config: ConfigValues
    ) -> None:
        hook = _policy_hook(self.profile, "can_assign_host")
        if hook is not None and not hook(host, target, result, config):
            raise ValueError(
                "The selected host does not meet eligibility rules for assignment."
            )

    def _exclusion_reason(
        self,
        target: TargetObject,
        host: Optional[HostObject],
        result: Any,
        config: ConfigValues,
    ) -> Optional[str]:
        hook = _policy_hook(self.profile, "count_exclusion_reason")
        if hook is None:
            return None
        return hook(target, host, result, config)

    def _border_uncertainty(
        self, host: HostObject, result: Any, config: ConfigValues
    ) -> tuple[bool, Optional[str]]:
        hook = _policy_hook(self.profile, "border_uncertainty")
        if hook is not None:
            return hook(host, result, config)
        unknown = bool(association_value(result, "membrane_unknown", False))
        return unknown, None

    def _class_spec(self, class_id: Optional[str]) -> Any:
        if not class_id:
            return None
        try:
            return class_spec_for(self.profile, str(class_id))
        except ValueError:
            return None

    def _is_assignable(self, class_id: Optional[str]) -> bool:
        spec = self._class_spec(class_id)
        return bool(spec is not None and spec.assignable_to_host)

    def _is_host_assignable(self, target: TargetObject) -> bool:
        if bool(getattr(target, "flagellated", False)):
            return False
        return self._is_assignable(target.class_id)

    def _manual_assignment_class(self, class_id: Optional[str]) -> Optional[str]:
        spec = self._class_spec(class_id)
        if spec is None:
            return None
        if spec.assignable_to_host:
            return str(spec.id)
        target_class = getattr(spec, "manual_assign_class", None)
        if not target_class:
            return None
        target_spec = self._class_spec(str(target_class))
        if target_spec is None or not target_spec.assignable_to_host:
            return None
        return str(target_spec.id)

    profile: ReviewProfile = field(compare=False, repr=False)
    excluded_hosts: set[int] = field(default_factory=set)
    discarded_hosts: set[int] = field(default_factory=set)
    # Sparse immutable original label footprints of discarded nuclei, archived
    # when a geometry edit first replaces the legacy intact label mask.
    discarded_host_runs: dict[int, tuple[tuple[int, int, int], ...]] = field(
        default_factory=dict
    )
    discarded_targets: set[int] = field(default_factory=set)
    # Reviewer-created origin for this review session only.  Origin is
    # tracked here, never inferred from the manual display flag; imported and
    # detector marks stay discardable instead of deletable.
    created_hosts: set[int] = field(default_factory=set)
    created_targets: set[int] = field(default_factory=set)
    territories: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    # Active territories whose persisted polygon fails the topology gate (for
    # example a legacy outline that no longer contains its nucleus or covers
    # another active object).  They stay editable/deletable but are suspended:
    # excluded from association and ordinary topology checks until repaired or
    # removed.  Derived on load, never serialized.
    territories_needing_repair: set[int] = field(default_factory=set)
    locked_hosts: set[int] = field(default_factory=set)
    # Geometry-only host locks: protect shape/territory/delete/discard
    # without freezing associations, membership, counts or border state.
    geometry_locked_hosts: set[int] = field(default_factory=set)
    locked_targets: set[int] = field(default_factory=set)

    # Monotonic ID watermarks: valid IDs are never reused after delete+add.
    next_host_id: int = 1
    next_target_id: int = 1
    # Explicit unassign survives recalculate (until assign/reclassify/unlock).
    unassigned_targets: set[int] = field(default_factory=set)
    # A manually chosen kind survives production demotion even without an owner.
    manual_kind_targets: set[int] = field(default_factory=set)
    # Only explicit owner choices pin an owner; automatic links stay relinkable.
    explicit_owner_targets: set[int] = field(default_factory=set)
    # Detector parasites explicitly repositioned by the reviewer.
    moved_targets: set[int] = field(default_factory=set)
    # Original detector coordinates of the first move for automatically
    # detected/imported targets, so target-channel merges suppress both footprints.
    moved_target_origins: dict[int, tuple[float, float]] = field(
        default_factory=dict
    )
    # Frozen lock state: (border_state, reason, membrane_unknown, included)
    locked_host_states: dict[int, tuple[Optional[str], Optional[str], bool, bool]] = field(
        default_factory=dict
    )
    pre_discard_count_states: dict[int, Optional[str]] = field(default_factory=dict)
    # Human edits awaiting deterministic reassociation.  Serialized so a
    # session saved before recalculation reopens with its pending work visible
    # to the editor and export worker.  Timers, undo stacks, gestures and
    # camera state stay editor-only and are never serialized.
    pending_edits: int = 0
    # Manual cluster split families: each family is >=2 disjoint non-empty
    # sorted target-ID parts.  Persisted without geometric cluster_id.
    split_families: list[list[list[int]]] = field(default_factory=list)

    def __deepcopy__(self, memo: dict[int, Any]) -> "ReviewState":
        """Copy mutable review state while sharing the immutable profile."""
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        for item in dataclass_fields(self):
            value = getattr(self, item.name)
            setattr(
                result,
                item.name,
                value if item.name == "profile" else copy.deepcopy(value, memo),
            )
        return result

    # ------------------------------------------------------------ persistence

    @classmethod
    def from_unreviewed(
        cls, profile: ReviewProfile, targets: list[TargetObject]
    ) -> ReviewState:
        """Import legacy manual links before the first review edit."""
        assignable = {
            spec.id for spec in profile.classes if spec.assignable_to_host
        }
        return cls(
            profile=profile,
            explicit_owner_targets={
                int(p.id)
                for p in targets
                if p.class_id in assignable
                and not bool(getattr(p, "flagellated", False))
                and p.manual
                and p.host_id is not None
            },
        )

    def to_dict(self) -> dict:
        """Serialize reviewer decisions for one image.

        Automatic diagnostics, derived counts, and the detection config are
        intentionally excluded: load rebuilds counts from the applied config
        and the stored decisions.
        """
        payload = {
            "pending_edits": int(self.pending_edits),
            "excluded_hosts": sorted(int(v) for v in self.excluded_hosts),
            "discarded_hosts": sorted(int(v) for v in self.discarded_hosts),
            "discarded_targets": sorted(int(v) for v in self.discarded_targets),
            "created_hosts": sorted(int(v) for v in self.created_hosts),
            "created_targets": sorted(int(v) for v in self.created_targets),
            "territories": {
                str(int(host_id)): [
                    [float(x), float(y)] for x, y in points
                ]
                for host_id, points in sorted(self.territories.items())
            },
            "locked_hosts": sorted(int(v) for v in self.locked_hosts),
            "geometry_locked_hosts": sorted(
                int(v) for v in self.geometry_locked_hosts
            ),
            "locked_targets": sorted(int(v) for v in self.locked_targets),
            "unassigned_targets": sorted(int(v) for v in self.unassigned_targets),
            "manual_kind_targets": sorted(int(v) for v in self.manual_kind_targets),
            "explicit_owner_targets": sorted(
                int(v) for v in self.explicit_owner_targets
            ),
            "locked_host_states": {
                str(int(host_id)): {
                    "border_state": state[0],
                    "uncertainty_reason": state[1],
                    "membrane_unknown": bool(state[2]),
                    "included": bool(state[3]),
                }
                for host_id, state in sorted(
                    self.locked_host_states.items()
                )
            },
            "pre_discard_count_states": {
                str(int(target_id)): state
                for target_id, state in sorted(
                    self.pre_discard_count_states.items()
                )
            },
            "next_host_id": int(self.next_host_id),
            "next_target_id": int(self.next_target_id),
        }
        if self.discarded_host_runs:
            payload["discarded_host_runs"] = {
                str(int(host_id)): [
                    [int(row), int(start), int(end)] for row, start, end in runs
                ]
                for host_id, runs in sorted(
                    self.discarded_host_runs.items()
                )
            }
        if self.moved_targets:
            payload["moved_targets"] = sorted(
                int(v) for v in self.moved_targets
            )
        if self.moved_target_origins:
            payload["moved_target_origins"] = {
                str(int(target_id)): [float(x), float(y)]
                for target_id, (x, y) in sorted(
                    self.moved_target_origins.items()
                )
            }
        if self.split_families:
            payload["split_families"] = [
                [[int(tid) for tid in part] for part in family]
                for family in _canonicalize_split_families(self.split_families)
            ]
        return payload

    @classmethod
    def from_dict(
        cls, payload: Any, profile: ReviewProfile
    ) -> "ReviewState":
        """Parse and validate a persisted review payload at the trust boundary."""
        if not isinstance(payload, dict):
            raise ValueError("Review data must be a JSON object.")
        payload = _migrate_legacy_review_payload(payload, profile)

        territories_raw = _parse_id_map(
            _require_field(payload, "territories"), "territories"
        )
        territories = {
            host_id: _parse_review_points(points, f"territories[{host_id}]")
            for host_id, points in territories_raw.items()
        }

        locked_raw = _parse_id_map(
            _require_field(payload, "locked_host_states"),
            "locked_host_states",
        )
        locked_states: dict[
            int, tuple[Optional[str], Optional[str], bool, bool]
        ] = {}
        for host_id, entry in locked_raw.items():
            label = f"locked_host_states[{host_id}]"
            entry = _parse_review_object(entry, label)
            border_state = _require_field(entry, "border_state", label)
            if border_state is not None and border_state not in _BORDER_STATES:
                raise ValueError(
                    f"Review '{label}.border_state' must be 'in', 'out', or null."
                )
            reason = _require_field(entry, "uncertainty_reason", label)
            if reason is not None and (
                not isinstance(reason, str) or not reason
            ):
                raise ValueError(
                    f"Review '{label}.uncertainty_reason' must be a "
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
            locked_states[host_id] = (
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
        for target_id, state in pre_raw.items():
            if state is not None and state not in _COUNT_STATES:
                raise ValueError(
                    "Review 'pre_discard_count_states"
                    f"[{target_id}]' has an invalid count state."
                )
            pre_states[target_id] = state

        next_host = _parse_review_int(
            _require_field(payload, "next_host_id"), "next_host_id"
        )
        if next_host < 1:
            raise ValueError("Review 'next_host_id' must be >= 1.")
        next_target = _parse_review_int(
            _require_field(payload, "next_target_id"), "next_target_id"
        )
        if next_target < 1:
            raise ValueError("Review 'next_target_id' must be >= 1.")

        pending_raw = payload.get("pending_edits", 0)
        pending_edits = _parse_review_int(pending_raw, "pending_edits")
        if pending_edits < 0:
            raise ValueError("Review 'pending_edits' must be >= 0.")

        discarded_hosts = _parse_id_list(payload, "discarded_hosts")
        discarded_host_runs = (
            _parse_discarded_host_runs(
                payload["discarded_host_runs"], discarded_hosts
            )
            if "discarded_host_runs" in payload
            else {}
        )
        moved_targets = (
            _parse_id_list(payload, "moved_targets")
            if "moved_targets" in payload
            else set()
        )
        moved_target_origins = (
            _parse_moved_target_origins(payload["moved_target_origins"])
            if "moved_target_origins" in payload
            else {}
        )
        split_families = (
            _parse_split_families(payload["split_families"])
            if "split_families" in payload
            else []
        )

        return cls(
            profile=profile,
            pending_edits=pending_edits,
            excluded_hosts=_parse_id_list(payload, "excluded_hosts"),
            discarded_hosts=discarded_hosts,
            discarded_host_runs=discarded_host_runs,
            discarded_targets=_parse_id_list(payload, "discarded_targets"),
            created_hosts=_parse_id_list(payload, "created_hosts"),
            created_targets=_parse_id_list(payload, "created_targets"),
            territories=territories,
            locked_hosts=_parse_id_list(payload, "locked_hosts"),
            geometry_locked_hosts=_parse_id_list(
                payload, "geometry_locked_hosts"
            ),
            locked_targets=_parse_id_list(payload, "locked_targets"),
            next_host_id=next_host,
            next_target_id=next_target,
            unassigned_targets=_parse_id_list(payload, "unassigned_targets"),
            manual_kind_targets=_parse_id_list(payload, "manual_kind_targets"),
            explicit_owner_targets=_parse_id_list(
                payload, "explicit_owner_targets"
            ),
            moved_targets=moved_targets,
            moved_target_origins=moved_target_origins,
            locked_host_states=locked_states,
            pre_discard_count_states=pre_states,
            split_families=split_families,
        )

    def validate_against(self, result: Any) -> None:
        """Validate that every referenced ID exists in the loaded analysis result."""
        nucleus_ids = {int(nucleus.id) for nucleus in result.hosts}
        nucleus_ids.update(int(b.id) for b in result.border_hosts)
        parasite_ids = {int(p.id) for p in result.targets}

        nucleus_refs = (
            ("excluded_hosts", self.excluded_hosts),
            ("discarded_hosts", self.discarded_hosts),
            ("created_hosts", self.created_hosts),
            ("locked_hosts", self.locked_hosts),
            ("geometry_locked_hosts", self.geometry_locked_hosts),
            ("territories", set(self.territories)),
            ("locked_nucleus_states", set(self.locked_host_states)),
        )
        for label, ids in nucleus_refs:
            missing = sorted(ids - nucleus_ids)
            if missing:
                raise ValueError(
                    f"Review '{label}' references unknown nucleus ID(s): {missing}."
                )

        parasite_refs = (
            ("discarded_targets", self.discarded_targets),
            ("created_targets", self.created_targets),
            ("locked_targets", self.locked_targets),
            ("unassigned_parasites", self.unassigned_targets),
            ("manual_kind_parasites", self.manual_kind_targets),
            ("explicit_owner_parasites", self.explicit_owner_targets),
            ("moved_parasites", self.moved_targets),
            ("moved_parasite_origins", set(self.moved_target_origins)),
            (
                "pre_discard_count_states",
                set(self.pre_discard_count_states),
            ),
        )
        for label, ids in parasite_refs:
            missing = sorted(ids - parasite_ids)
            if missing:
                raise ValueError(
                    f"Review '{label}' references unknown parasite ID(s): {missing}."
                )

        if self.split_families:
            targets_by_id = {
                int(target.id): target for target in result.targets
            }
            active_ids = {
                int(target.id)
                for target in result.targets
                if int(target.id) not in self.discarded_targets
                and self._is_host_assignable(target)
            }
            pruned: list[list[list[int]]] = []
            for family in self.split_families:
                parts: list[list[int]] = []
                for part in family:
                    kept = sorted(
                        {
                            int(tid)
                            for tid in part
                            if int(tid) in active_ids
                            and int(tid) in targets_by_id
                        }
                    )
                    if kept:
                        parts.append(kept)
                if len(parts) >= 2 or (len(family) == 1 and parts):
                    pruned.append(parts)
            self.split_families = _canonicalize_split_families(pruned)

        stray_locked = sorted(
            set(self.locked_host_states) - self.locked_hosts
        )
        if stray_locked:
            raise ValueError(
                "Review 'locked_nucleus_states' contains unlocked nucleus "
                f"ID(s): {stray_locked}."
            )
        stray_origins = sorted(
            set(self.moved_target_origins) - self.moved_targets
        )
        if stray_origins:
            raise ValueError(
                "Review 'moved_parasite_origins' contains parasite ID(s) that "
                f"are not moved: {stray_origins}."
            )
        fake_origins = sorted(
            set(self.moved_target_origins) & self.created_targets
        )
        if fake_origins:
            raise ValueError(
                "Review 'moved_parasite_origins' cannot contain created "
                f"parasite ID(s): {fake_origins}."
            )
        stray_discarded = sorted(
            set(self.pre_discard_count_states) - self.discarded_targets
        )
        if stray_discarded:
            raise ValueError(
                "Review 'pre_discard_count_states' contains parasite ID(s) "
                f"that are not discarded: {stray_discarded}."
            )
        if self.split_families:
            pruned_families: list[list[list[int]]] = []
            for family in self.split_families:
                pruned_parts = [
                    sorted(int(tid) for tid in part if int(tid) in parasite_ids)
                    for part in family
                ]
                pruned_parts = [p for p in pruned_parts if p]
                if len(pruned_parts) >= 2:
                    pruned_families.append(pruned_parts)
            self.split_families = _canonicalize_split_families(pruned_families)

        stray_archived = sorted(
            set(self.discarded_host_runs) - self.discarded_hosts
        )
        if stray_archived:
            raise ValueError(
                "Review 'discarded_host_runs' contains nucleus ID(s) that "
                f"are not discarded: {stray_archived}."
            )
        shape = field_shape(result)
        if self.discarded_host_runs and shape is None:
            raise ValueError(
                "Review 'discarded_host_runs' requires an image shape."
            )
        if shape is not None:
            height, width = shape
            for nucleus_id, runs in sorted(
                self.discarded_host_runs.items()
            ):
                if not runs:
                    raise ValueError(
                        "Review 'discarded_host_runs"
                        f"[{nucleus_id}]' must contain at least one run."
                    )
                for row, start, end in runs:
                    if not (
                        0 <= row < height and 0 <= start < end <= width
                    ):
                        raise ValueError(
                            "Review 'discarded_host_runs"
                            f"[{nucleus_id}]' run ({row}, {start}, {end}) "
                            f"is outside the image ({height}, {width})."
                        )

        self.refresh_territories_needing_repair(result)
        if self.territories_needing_repair and int(self.pending_edits) < 1:
            # Legacy invalid polygons are excluded from relation calculations.
            # Request a lazy deterministic recalculation on load/export.
            self.pending_edits = 1

    # ------------------------------------------------------------------ lookups

    def _find_nucleus(self, result: Any, nucleus_id: int) -> HostObject:
        for nucleus in result.hosts:
            if int(nucleus.id) == int(nucleus_id):
                return nucleus
        for blocker in result.border_hosts:
            if int(blocker.id) == int(nucleus_id):
                return blocker
        if int(nucleus_id) < 0:
            raise ValueError(f"Border blocker #{nucleus_id} not found.")
        raise ValueError(f"Nucleus #{nucleus_id} not found.")

    def _find_parasite(self, result: Any, parasite_id: int) -> TargetObject:
        for parasite in result.targets:
            if int(parasite.id) == int(parasite_id):
                return parasite
        raise ValueError(f"Parasite #{parasite_id} not found.")

    def _require_selection(
        self, result: Any, selection: Any, expected: Optional[str] = None
    ) -> tuple[str, int, Any]:
        kind, object_id = _parse_selection(selection)
        if expected == "host":
            expected = "nucleus"
        elif expected == "target":
            expected = "parasite"
        if expected is not None and kind != expected:
            if expected == "nucleus":
                raise ValueError("Select a nucleus.")
            raise ValueError("Select a parasite.")
        if kind == "nucleus":
            return kind, object_id, self._find_nucleus(result, object_id)
        return kind, object_id, self._find_parasite(result, object_id)

    def _parasite_locked(self, parasite: TargetObject) -> bool:
        return (
            int(parasite.id) in self.locked_targets
            or parasite.host_id in self.locked_hosts
        )

    def is_locked(self, selection: Any, result: Any) -> bool:
        """Return whether the selected object exists and is effectively locked."""
        try:
            kind, object_id = _parse_selection(selection)
        except ValueError:
            return False
        if kind == "nucleus":
            exists = any(int(n.id) == object_id for n in result.hosts) or any(
                int(b.id) == object_id for b in result.border_hosts
            )
            return exists and object_id in self.locked_hosts
        parasite = next(
            (p for p in result.targets if int(p.id) == object_id), None
        )
        if parasite is None:
            return False
        return object_id in self.locked_targets or (
            parasite.host_id in self.locked_hosts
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
        exists = any(int(n.id) == object_id for n in result.hosts) or any(
            int(b.id) == object_id for b in result.border_hosts
        )
        return exists and (
            object_id in self.locked_hosts
            or object_id in self.geometry_locked_hosts
        )

    def _nucleus_locked(self, nucleus_id: int) -> bool:
        return (
            int(nucleus_id) in self.locked_hosts
            or int(nucleus_id) in self.geometry_locked_hosts
        )

    def _peek_new_nucleus_id(self, result: Any) -> int:
        highest = max(
            (int(n.id) for n in result.hosts if int(n.id) > 0), default=0
        )
        return max(int(self.next_host_id), highest + 1)

    def _new_parasite_id(self, result: Any) -> int:
        highest = max(
            (int(p.id) for p in result.targets if int(p.id) > 0), default=0
        )
        new_id = max(int(self.next_target_id), highest + 1)
        self.next_target_id = new_id + 1
        return new_id

    def _ensure_target_editable(
        self, parasite: TargetObject, action: str
    ) -> None:
        self._ensure_parasite_editable(parasite, action)

    def _ensure_parasite_editable(
        self, parasite: TargetObject, action: str
    ) -> None:
        if int(parasite.id) in self.discarded_targets:
            raise ValueError(
                f"Restore the discarded parasite before {action}."
            )
        if self._parasite_locked(parasite):
            raise ValueError(
                f"The parasite is locked; unlock it with K before {action}."
            )

    def _ensure_nucleus_active(
        self, nucleus: HostObject, action: str, *, check_locked: bool = True
    ) -> None:
        if int(nucleus.id) in self.discarded_hosts:
            raise ValueError(f"Restore the discarded nucleus before {action}.")
        if check_locked and int(nucleus.id) in self.locked_hosts:
            raise ValueError(
                f"The nucleus is locked; unlock it with K before {action}."
            )

    def _ensure_nucleus_geometry_editable(
        self, nucleus: HostObject, action: str
    ) -> None:
        if int(nucleus.id) in self.discarded_hosts:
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
        raster = rasterize_polygon_crop(points, labels.shape)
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
                owner not in self.discarded_hosts
                and owner not in self.territories_needing_repair
            )
        ):
            ignored = self.discarded_hosts - {owner} if restoring else self.discarded_hosts
            self._validate_territory_polygon(labels, owner, own_points, ignored)
        for other, points in sorted(self.territories.items()):
            if (
                other == owner
                or other <= 0
                or other in self.discarded_hosts
                or other in self.territories_needing_repair
            ):
                continue
            raster = rasterize_polygon_crop(points, labels.shape)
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
        labels = ensure_result_host_labels(
            result, self._resolve_config(None, result), self
        )
        arr = np.asarray(labels) if labels is not None else None
        active_nuclei = {
            int(nucleus.id)
            for nucleus in result.hosts
            if int(nucleus.id) not in self.discarded_hosts
        }
        ignored = {int(v) for v in self.discarded_hosts}
        flagged: set[int] = set()
        for owner_id, points in sorted(self.territories.items()):
            owner = int(owner_id)
            if owner in self.discarded_hosts:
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
        normalizer = _policy_hook(self.profile, "normalize_command")
        if normalizer is not None:
            name = normalizer(name)
        if name == "draw_host":
            return self._draw_nucleus(result, payload)
        if name == "add_target" or name.startswith("add_target:"):
            class_id = (
                name.split(":", 1)[1]
                if ":" in name and name.split(":", 1)[1]
                else selection
            )
            if not isinstance(class_id, str) or not class_id:
                class_id = "target"
            return self._add_parasite(result, str(class_id), payload)
        if name == "draw_territory":
            return self._draw_territory(result, selection, payload)
        if name == "delete_territory":
            return self._delete_territory(result, selection)
        if name == "move_target":
            return self._move_parasite(result, selection, payload)
        if name == "reclassify_target" or name.startswith("reclassify_target:"):
            class_id = (
                name.split(":", 1)[1]
                if ":" in name and name.split(":", 1)[1]
                else payload
            )
            if not isinstance(class_id, str) or not class_id:
                raise ValueError("reclassify_target requires a class_id")
            return self._reclassify(result, selection, str(class_id))
        if name == "assign_host":
            return self._assign(result, selection, payload)
        if name == "unassign_host":
            return self._unassign(result, selection, payload)
        if name in ("exclude", "exclude_host", "exclude_target"):
            return self._exclude(result, selection)
        if name in ("discard", "discard_host", "discard_target"):
            return self._discard(result, selection)
        if name in ("delete", "delete_host", "delete_target"):
            return self._delete(result, selection)
        if name in ("lock", "unlock"):
            return self._lock(result, selection)
        if name in ("lock_geometry", "unlock_geometry"):
            return self._lock_geometry(result, selection)
        if name == "split_cluster":
            return self.split_targets(
                result, payload if selection is None else selection
            )
        if name == "merge_clusters":
            return self.merge_split_family(
                result, payload if selection is None else selection
            )
        raise ValueError(f"Unknown review command: {name}")

    def copy_active_nuclei_labels(self, labels: np.ndarray) -> np.ndarray:
        """Return a private int32 label copy with all discarded IDs cleared."""
        copied = np.asarray(labels, dtype=np.int32).copy()
        if self.discarded_hosts:
            discarded = tuple(int(v) for v in self.discarded_hosts)
            copied[np.isin(copied, discarded)] = 0
        return copied

    def commit_nuclei_labels(self, result: Any, labels: np.ndarray) -> None:
        """Archive original discarded footprints, then replace the result labels."""
        previous = getattr(result, "nuclei_labels", None)
        if previous is not None:
            previous_labels = np.asarray(previous)
            for nucleus_id in sorted(
                int(v) for v in self.discarded_hosts
            ):
                if nucleus_id in self.discarded_host_runs:
                    continue
                mask = previous_labels == nucleus_id
                if not bool(mask.any()):
                    continue
                self.discarded_host_runs[nucleus_id] = _mask_to_runs(mask)
        result.host_labels = labels

    def discarded_nucleus_mask(
        self, nucleus_id: int
    ) -> Optional[tuple[np.ndarray, int, int]]:
        """Return (cropped binary uint8 mask, x0, y0) for an archived nucleus."""
        runs = self.discarded_host_runs.get(int(nucleus_id))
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
        shape = field_shape(result)
        if shape is None:
            raise ValueError("No image is loaded to draw the nucleus.")
        height, width = shape
        previous_labels = result.host_labels
        original = ensure_result_host_labels(
            result, self._resolve_config(None, result), self
        )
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
        nucleus = HostObject(
            id=nucleus_id,
            geometry=Geometry(
                x=center_x,
                y=center_y,
                area=area,
                solidity=solidity,
                equiv_radius=radius,
                contour_xy=list(points),
                mean_intensity=0.0,
            ),
            touches_border=touches,
            manual=True,
            border_state="in",
        )
        self._validate_drawn_host(
            nucleus, result, self._resolve_config(None, result)
        )
        labels[free] = nucleus_id
        # Reject before touching the result, ID watermark, or model.
        try:
            self.validate_nucleus_territories(labels, nucleus_id)
        except ValueError:
            if result.host_labels is not previous_labels:
                result.host_labels = previous_labels
            raise
        self.next_host_id = nucleus_id + 1
        result.hosts.append(nucleus)
        self.commit_nuclei_labels(result, labels)
        self.created_hosts.add(nucleus_id)
        return True

    def _add_parasite(self, result: Any, kind: str, payload: Any) -> bool:
        base_class_id, flagellated = self._resolve_manual_kind(kind)
        if self._class_spec(base_class_id) is None:
            raise ValueError(f"Unknown target class: {kind}")
        x, y = _normalize_point(payload)
        parasite_id = self._new_parasite_id(result)
        parasite = TargetObject(
            id=parasite_id,
            geometry=Geometry(
                x=x,
                y=y,
                area=0,
                solidity=1.0,
                peak_intensity=0.0,
            ),
            class_id=base_class_id,
            flagellated=flagellated,
            measurements={"tail_length": 0.0, "aspect_ratio": 1.0},
            manual=True,
        )
        self.manual_kind_targets.add(parasite_id)
        result.targets.append(parasite)
        self.created_targets.add(parasite_id)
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
        previous_labels = result.host_labels
        labels = ensure_result_host_labels(
            result, self._resolve_config(None, result), self
        )
        if labels is None:
            raise ValueError("No image is loaded to draw the territory.")
        arr = np.asarray(labels)
        if arr.ndim != 2:
            raise ValueError("No valid label map is loaded to draw the territory.")
        ignored = {int(v) for v in self.discarded_hosts}
        try:
            self._validate_territory_polygon(
                arr, int(nucleus_id), points, ignored
            )
        except ValueError:
            if result.host_labels is not previous_labels:
                result.host_labels = previous_labels
            raise
        existing = self.territories.get(nucleus_id)
        if existing == points:
            if nucleus_id in self.territories_needing_repair:
                self.territories_needing_repair.discard(nucleus_id)
                return True
            if result.host_labels is not previous_labels:
                result.host_labels = previous_labels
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
        _, parasite_id, parasite = self._require_selection(
            result, selection, "parasite"
        )
        self._ensure_parasite_editable(parasite, "moving it")
        x, y = _normalize_point(payload)
        if float(parasite.x) == x and float(parasite.y) == y:
            return False
        # A pinned parasite that moves next to new neighbours joins them and
        # takes their owner instead of dragging its own onto them.
        mates_before = (
            self._cluster_mates(result, parasite_id)
            if parasite.manual and parasite.host_id is not None
            else None
        )
        if (
            parasite_id not in self.created_targets
            and parasite_id not in self.moved_targets
        ):
            self.moved_target_origins[parasite_id] = (
                float(parasite.x),
                float(parasite.y),
            )
        parasite.x = x
        parasite.y = y
        self.moved_targets.add(parasite_id)
        self._remove_target_from_split_families(parasite_id)
        if mates_before is not None:
            owner = parasite.host_id
            explicit = parasite_id in self.explicit_owner_targets
            parasite.host_id = None
            parasite.manual = False
            self.explicit_owner_targets.discard(parasite_id)
            if not self._cluster_mates(result, parasite_id) - mates_before:
                parasite.host_id = owner
                parasite.manual = True
                if explicit:
                    self.explicit_owner_targets.add(parasite_id)
        return True

    def _cluster_mates(self, result: Any, target_id: int) -> set[int]:
        """IDs sharing an automatic cluster with ``target_id`` (itself included)."""
        for group in self.cluster_groups(result):
            ids = {int(m.id) for m in group}
            if target_id in ids:
                return ids
        return set()

    def _resolve_manual_kind(self, kind_id: str) -> tuple[str, bool]:
        resolver = _policy_hook(self.profile, "resolve_manual_kind")
        if resolver is not None:
            resolved = resolver(kind_id)
            if not isinstance(resolved, tuple) or len(resolved) != 2:
                raise ValueError(f"Unknown target class: {kind_id}")
            base_id, flagellated = resolved
            return str(base_id), bool(flagellated)
        return kind_id, False

    def _reclassify(
        self, result: Any, selection: Any, class_id: str
    ) -> bool:
        base_class_id, flagellated = self._resolve_manual_kind(class_id)
        spec = self._class_spec(base_class_id)
        if spec is None:
            raise ValueError(f"Unknown target class: {class_id}")
        _, target_id, target = self._require_selection(result, selection, "target")
        self._ensure_target_editable(target, "reclassifying it")
        before = (
            target.class_id,
            bool(target.flagellated),
            bool(target.manual),
            target.host_id,
            target.count_state,
            bool(target.membrane_unknown),
            target.uncertainty_reason,
            target_id in self.unassigned_targets,
            target_id in self.explicit_owner_targets,
            target_id in self.manual_kind_targets,
        )
        if flagellated or not spec.assignable_to_host:
            target.class_id = base_class_id
            target.flagellated = bool(flagellated)
            target.host_id = None
            self.unassigned_targets.discard(target_id)
            self.explicit_owner_targets.discard(target_id)
            self._remove_target_from_split_families(target_id)
            target.count_state = None
            target.manual = True
        else:
            had_manual = bool(target.manual)
            target.class_id = base_class_id
            target.flagellated = False
            self.unassigned_targets.discard(target_id)
            if target.host_id is not None:
                valid_owners = {int(n.id) for n in result.hosts}
                valid_owners.update(int(b.id) for b in result.border_hosts)
                if target.host_id not in valid_owners:
                    target.host_id = None
            target.manual = bool(had_manual or target.host_id is None)
            if target.count_state in ("excluded_manual", "unassigned_manual"):
                target.count_state = None
        self.manual_kind_targets.add(target_id)
        target.membrane_unknown = False
        target.uncertainty_reason = None
        after = (
            target.class_id,
            bool(target.flagellated),
            bool(target.manual),
            target.host_id,
            target.count_state,
            bool(target.membrane_unknown),
            target.uncertainty_reason,
            target_id in self.unassigned_targets,
            target_id in self.explicit_owner_targets,
            target_id in self.manual_kind_targets,
        )
        return before != after

    def _assign(self, result: Any, selection: Any, payload: Any) -> bool:
        _, parasite_id, parasite = self._require_selection(
            result, selection, "parasite"
        )
        assignment_class = self._manual_assignment_class(parasite.class_id)
        if assignment_class is None or parasite.flagellated:
            raise ValueError("Only host-assignable targets can be assigned.")
        owner_id = _owner_id(payload)
        cfg = self._resolve_config(None, result)
        if owner_id < 0:
            owner = next(
                (b for b in result.border_hosts if int(b.id) == owner_id), None
            )
            if owner is None:
                raise ValueError("Select a valid target nucleus.")
            self._can_assign_host(owner, parasite, result, cfg)
        else:
            owner = next(
                (n for n in result.hosts if int(n.id) == owner_id), None
            )
            if owner is None:
                raise ValueError("Select a valid target nucleus.")
        if owner_id in self.discarded_hosts:
            raise ValueError("The target nucleus is discarded.")
        if owner_id in self.locked_hosts:
            raise ValueError("The target nucleus is locked.")

        # Expand atomic assign to the whole manual split-family part or
        # automatic spatial cluster (or tie-split subcluster sharing host_id).
        targets_to_assign = [parasite]
        family_pos = self.find_split_family(parasite_id)
        if family_pos is not None:
            fam_idx, part_idx = family_pos
            part_ids = set(self.split_families[fam_idx][part_idx])
            discarded = self.discarded_targets
            by_id = {
                int(t.id): t
                for t in result.targets
                if int(t.id) not in discarded
            }
            targets_to_assign = [
                by_id[mid] for mid in sorted(part_ids) if mid in by_id
            ]
        else:
            for group in self.cluster_groups(result, cfg):
                if any(int(m.id) == parasite_id for m in group):
                    distinct_hosts = {m.host_id for m in group} - {None}
                    # Tie subclusters are separate units; unowned newcomers
                    # travel with whichever one was picked.
                    if len(distinct_hosts) > 1 and parasite.host_id is not None:
                        targets_to_assign = [
                            m for m in group if m.host_id in (None, parasite.host_id)
                        ]
                    else:
                        targets_to_assign = list(group)
                    break

        # Prevalidate all members before mutating any state.  An action on a
        # cluster also moves its locked members; a lone locked one is refused.
        if len(targets_to_assign) < 2:
            self._ensure_parasite_editable(parasite, "assigning it")
        validated: list[tuple[int, Any, str]] = []
        for member in targets_to_assign:
            mid = int(member.id)
            m_class = self._manual_assignment_class(member.class_id)
            if m_class is None or member.flagellated:
                raise ValueError("Only host-assignable targets can be assigned.")
            if owner_id < 0:
                self._can_assign_host(owner, member, result, cfg)
            validated.append((mid, member, m_class))

        any_changed = False
        for mid, member, m_class in validated:
            if self._set_manual_owner(mid, member, m_class, owner_id):
                any_changed = True
        return any_changed

    def _set_manual_owner(
        self, target_id: int, target: Any, class_id: str, owner_id: int
    ) -> bool:
        """Record ``owner_id`` as the human-chosen owner; True if it changed."""
        changed = (
            target.class_id != class_id
            or target.host_id != owner_id
            or not target.manual
            or target_id in self.unassigned_targets
            or target.count_state is not None
            or bool(target.membrane_unknown)
            or target.uncertainty_reason is not None
            or target_id not in self.explicit_owner_targets
            or target_id not in self.manual_kind_targets
        )
        target.class_id = class_id
        target.host_id = owner_id
        target.manual = True
        self.unassigned_targets.discard(target_id)
        self.explicit_owner_targets.add(target_id)
        self.manual_kind_targets.add(target_id)
        target.count_state = None
        target.membrane_unknown = False
        target.uncertainty_reason = None
        return changed

    def _unassign(
        self, result: Any, selection: Any, whole_cluster_ids: Any = None
    ) -> bool:
        _, parasite_id, parasite = self._require_selection(
            result, selection, "parasite"
        )
        # Unassigning a whole cluster releases its locked members too.
        if parasite_id not in (whole_cluster_ids or ()):
            self._ensure_parasite_editable(parasite, "unassigning it")
        if not self._is_assignable(parasite.class_id) or parasite.flagellated:
            raise ValueError("Only host-assignable targets can be unassigned.")
        targets = [parasite]
        family_pos = self.find_split_family(parasite_id)
        # A cluster joined by hand behaves like any other: one member unassigned
        # alone leaves it.  Split parts stay atomic.
        if (
            family_pos is not None
            and len(self.split_families[family_pos[0]]) == 1
            and parasite_id not in (whole_cluster_ids or ())
        ):
            self._remove_target_from_split_families(parasite_id)
            family_pos = None
        if family_pos is not None:
            fam_idx, part_idx = family_pos
            discarded = self.discarded_targets
            by_id = {
                int(t.id): t
                for t in result.targets
                if int(t.id) not in discarded
            }
            part_targets = [
                by_id[int(mid)]
                for mid in self.split_families[fam_idx][part_idx]
                if int(mid) in by_id
            ]
            for member in part_targets:
                if int(member.id) == parasite_id:
                    continue
                self._ensure_parasite_editable(member, "unassigning it")
                if not self._is_assignable(member.class_id) or member.flagellated:
                    raise ValueError("Only host-assignable targets can be unassigned.")
            targets = part_targets or [parasite]
        changed = False
        for target in targets:
            target_id = int(target.id)
            target_changed = (
                target.host_id is not None
                or not target.manual
                or target_id not in self.unassigned_targets
                or target.count_state != "unassigned_manual"
                or bool(target.membrane_unknown)
                or target.uncertainty_reason is not None
                or target_id in self.explicit_owner_targets
                or target_id not in self.manual_kind_targets
            )
            target.host_id = None
            target.manual = True
            self.unassigned_targets.add(target_id)
            self.explicit_owner_targets.discard(target_id)
            self.manual_kind_targets.add(target_id)
            target.count_state = "unassigned_manual"
            target.membrane_unknown = False
            target.uncertainty_reason = None
            changed = changed or target_changed
        return changed

    def _exclude(self, result: Any, selection: Any) -> bool:
        _, nucleus_id, nucleus = self._require_selection(
            result, selection, "nucleus"
        )
        self._ensure_nucleus_active(nucleus, "changing its inclusion")
        if nucleus_id in self.excluded_hosts:
            self.excluded_hosts.remove(nucleus_id)
        else:
            self.excluded_hosts.add(nucleus_id)
        return True

    def _discard(self, result: Any, selection: Any) -> bool:
        kind, object_id, target = self._require_selection(result, selection)
        if kind == "nucleus":
            if object_id in self.discarded_hosts:
                archived = self.discarded_host_runs.get(object_id)
                original = ensure_result_host_labels(
                    result, self._resolve_config(None, result), self
                )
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
                                    "Review 'discarded_host_runs' footprint "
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
                self.discarded_host_runs.pop(object_id, None)
                self.discarded_hosts.remove(object_id)
                self.territories_needing_repair.discard(object_id)
                return True
            self._ensure_nucleus_geometry_editable(target, "discarding it")
            for parasite in result.targets:
                if parasite.host_id == object_id and self.is_locked(
                    ("parasite", int(parasite.id)), result
                ):
                    raise ValueError(
                        "The nucleus has locked parasites; "
                        "unlock them with K before discarding it."
                    )
            self.discarded_hosts.add(object_id)
            # Territory geometry stays saved with the same owner but is
            # suspended; active repair flags only describe active owners.
            self.territories_needing_repair.discard(object_id)
            # Discard retains the nucleus for restore, but fully removes it from
            # association.  Automatic owner links are released and stay
            # relinkable; explicit links (including manual owners from legacy
            # sessions) keep their owner ID and become valid again on restore.
            for parasite in result.targets:
                if (
                    parasite.host_id == object_id
                    and int(parasite.id) not in self.discarded_targets
                ):
                    if int(parasite.id) in self.explicit_owner_targets:
                        if self._is_assignable(parasite.class_id):
                            parasite.count_state = None
                            parasite.membrane_unknown = False
                            parasite.uncertainty_reason = None
                        continue
                    parasite.host_id = None
                    if self._is_assignable(parasite.class_id):
                        parasite.count_state = None
                        parasite.membrane_unknown = False
                        parasite.uncertainty_reason = None
            return True

        parasite_id = object_id
        if parasite_id in self.discarded_targets:
            self.discarded_targets.remove(parasite_id)
            previous = self.pre_discard_count_states.pop(parasite_id, _MISSING)
            target.count_state = (
                None if previous is _MISSING else previous  # type: ignore[assignment]
            )
            return True
        self._ensure_parasite_editable(target, "discarding it")
        self.discarded_targets.add(parasite_id)
        self._remove_target_from_split_families(parasite_id)
        self.pre_discard_count_states[parasite_id] = target.count_state
        # Keep kind and assigned_cell_id intact for a faithful restore, but
        # remove the parasite from all counts without reclassifying it.
        target.count_state = "excluded_manual"
        target.membrane_unknown = False
        target.uncertainty_reason = None
        return True

    def _delete(self, result: Any, selection: Any) -> bool:
        kind, object_id, target = self._require_selection(result, selection)
        if kind == "nucleus":
            if self._nucleus_locked(object_id):
                raise ValueError(
                    "The nucleus is locked; unlock it with K before deleting it."
                )
            if any(p.host_id == object_id for p in result.targets):
                raise ValueError(
                    "The nucleus has associated parasites; discard it to "
                    "release them or delete the parasites first."
                )
            if object_id not in self.created_hosts:
                raise ValueError(
                    "Only nuclei you created can be deleted; discard imported "
                    "or detected nuclei instead."
                )
            if target in result.border_hosts:
                result.border_hosts.remove(target)
            else:
                result.hosts.remove(target)
            if result.host_labels is not None:
                labels = np.asarray(result.host_labels, dtype=np.int32).copy()
                labels[labels == object_id] = 0
                result.host_labels = labels
            self.excluded_hosts.discard(object_id)
            self.discarded_hosts.discard(object_id)
            self.discarded_host_runs.pop(object_id, None)
            self.locked_hosts.discard(object_id)
            self.geometry_locked_hosts.discard(object_id)
            self.locked_host_states.pop(object_id, None)
            self.territories.pop(object_id, None)
            self.territories_needing_repair.discard(object_id)
            self.created_hosts.discard(object_id)
            return True

        if self._parasite_locked(target):
            raise ValueError(
                "The parasite is locked; unlock it with K before deleting it."
            )
        if object_id not in self.created_targets:
            raise ValueError(
                "Only parasites you created can be deleted; discard imported "
                "or detected parasites instead."
            )
        result.targets.remove(target)
        self.discarded_targets.discard(object_id)
        self.locked_targets.discard(object_id)
        self.unassigned_targets.discard(object_id)
        self.manual_kind_targets.discard(object_id)
        self.explicit_owner_targets.discard(object_id)
        self.moved_targets.discard(object_id)
        self.moved_target_origins.pop(object_id, None)
        self.pre_discard_count_states.pop(object_id, None)
        self.created_targets.discard(object_id)
        self._remove_target_from_split_families(object_id)
        return True

    def _lock(self, result: Any, selection: Any) -> bool:
        kind, object_id, target = self._require_selection(result, selection)
        if kind == "nucleus":
            if object_id in self.discarded_hosts:
                raise ValueError(
                    "Restore the discarded nucleus before locking or unlocking it."
                )
            if object_id in self.locked_hosts:
                self.locked_hosts.remove(object_id)
                self.locked_host_states.pop(object_id, None)
                return True
            included = (
                object_id not in self.excluded_hosts
                and effective_border_state(target) != "out"
            )
            self.locked_host_states[object_id] = (
                target.border_state,
                target.uncertainty_reason,
                bool(target.membrane_unknown),
                bool(included),
            )
            self.locked_hosts.add(object_id)
            return True

        parasite_id = object_id
        if parasite_id in self.discarded_targets:
            raise ValueError(
                "Restore the discarded parasite before locking or unlocking it."
            )
        host_locked = target.host_id in self.locked_hosts
        if parasite_id in self.locked_targets:
            if host_locked:
                raise ValueError(
                    "The parasite is locked by its host nucleus; "
                    "unlock the nucleus first."
                )
            self.locked_targets.remove(parasite_id)
            return True
        if host_locked:
            raise ValueError(
                "The parasite is already locked by its host nucleus."
            )
        self.locked_targets.add(parasite_id)
        return True

    def _lock_geometry(self, result: Any, selection: Any) -> bool:
        """Toggle a host geometry-only lock without touching full locks."""
        _, object_id, _ = self._require_selection(result, selection, "nucleus")
        if object_id in self.discarded_hosts:
            raise ValueError(
                "Restore the discarded nucleus before locking or unlocking it."
            )
        if object_id in self.geometry_locked_hosts:
            self.geometry_locked_hosts.remove(object_id)
        else:
            self.geometry_locked_hosts.add(object_id)
        return True

    # ------------------------------------------------------------- derived state

    def _locked_inclusion(self, nucleus: HostObject) -> bool:
        frozen = self.locked_host_states.get(int(nucleus.id))
        if frozen is not None:
            return bool(frozen[3])
        return effective_border_state(nucleus) != "out"

    def _refresh_count_states(
        self, result: Any, config: Optional[ConfigValues] = None
    ) -> None:
        nuclei_by_id = {int(n.id): n for n in result.hosts}
        blockers_by_id = {int(b.id): b for b in result.border_hosts}

        def set_normal(parasite: TargetObject) -> None:
            parasite.count_state = None
            parasite.membrane_unknown = False
            parasite.uncertainty_reason = None

        def set_excluded_manual(parasite: TargetObject) -> None:
            parasite.count_state = "excluded_manual"
            parasite.membrane_unknown = False
            parasite.uncertainty_reason = None

        def set_unassigned(parasite: TargetObject) -> None:
            parasite.count_state = "unassigned_manual"
            parasite.membrane_unknown = False
            parasite.uncertainty_reason = None

        cfg = self._resolve_config(config, result)
        for parasite in result.targets:
            parasite_id = int(parasite.id)
            if parasite_id in self.discarded_targets:
                set_excluded_manual(parasite)
                continue
            if bool(getattr(parasite, "flagellated", False)):
                parasite.host_id = None
                set_normal(parasite)
                continue
            if not self._is_assignable(parasite.class_id):
                set_normal(parasite)
                continue
            if parasite_id in self.unassigned_targets:
                set_unassigned(parasite)
                continue

            owner_id = parasite.host_id
            if owner_id is None:
                set_unassigned(parasite)
                continue
            if owner_id in self.discarded_hosts:
                set_unassigned(parasite)
                continue
            if owner_id in self.excluded_hosts:
                set_excluded_manual(parasite)
                continue

            owner_nucleus = nuclei_by_id.get(owner_id)
            owner_host = owner_nucleus or blockers_by_id.get(owner_id)
            reason = self._exclusion_reason(parasite, owner_host, result, cfg)
            if reason is not None:
                parasite.count_state = reason
                unknown, uncertainty = self._border_uncertainty(
                    owner_host, result, cfg
                ) if owner_host is not None else (False, None)
                parasite.membrane_unknown = unknown
                parasite.uncertainty_reason = uncertainty
                continue
            if owner_id in self.locked_hosts:
                frozen = self.locked_host_states.get(owner_id)
                included = bool(frozen[3]) if frozen is not None else False
                if included:
                    set_normal(parasite)
                else:
                    parasite.count_state = "excluded_border"
                    if frozen is not None:
                        parasite.uncertainty_reason = frozen[1]
                        parasite.membrane_unknown = bool(frozen[2])
                    else:
                        unknown, uncertainty = self._border_uncertainty(
                            owner_host, result, cfg
                        ) if owner_host is not None else (False, None)
                        parasite.membrane_unknown = unknown
                        parasite.uncertainty_reason = uncertainty
                continue

            if owner_host is None:
                set_unassigned(parasite)
                continue
            if effective_border_state(owner_host) == "out":
                parasite.count_state = "excluded_border"
                unknown, uncertainty = self._border_uncertainty(
                    owner_host, result, cfg
                )
                parasite.membrane_unknown = unknown
                parasite.uncertainty_reason = uncertainty
            else:
                set_normal(parasite)

    def _compute_authoritative_stats(
        self, result: Any, config: Optional[ConfigValues] = None
    ):
        shadow_nuclei: list[HostObject] = []
        for nucleus in result.hosts:
            nucleus_id = int(nucleus.id)
            if nucleus_id in self.discarded_hosts:
                continue
            if nucleus_id in self.excluded_hosts:
                continue
            clone = copy.copy(nucleus)
            if nucleus_id in self.locked_hosts:
                clone.border_state = (
                    "in" if self._locked_inclusion(nucleus) else "out"
                )
            else:
                clone.border_state = effective_border_state(nucleus)
            shadow_nuclei.append(clone)

        shadow_borders: list[HostObject] = []
        for blocker in result.border_hosts:
            blocker_id = int(blocker.id)
            if blocker_id in self.discarded_hosts:
                continue
            if blocker_id in self.excluded_hosts:
                continue
            clone = copy.copy(blocker)
            if blocker_id in self.locked_hosts:
                clone.border_state = (
                    "in" if self._locked_inclusion(blocker) else "out"
                )
            else:
                clone.border_state = effective_border_state(blocker)
            shadow_borders.append(clone)

        shadow_parasites: list[TargetObject] = []
        for parasite in result.targets:
            parasite_id = int(parasite.id)
            if parasite_id in self.discarded_targets:
                continue
            if parasite.count_state == "excluded_manual":
                continue
            owner = parasite.host_id
            if self._is_host_assignable(parasite):
                if owner in self.excluded_hosts:
                    continue
                if parasite.count_state == "unassigned_manual" and owner is not None:
                    # A stranded manual link still represents an orphan
                    # parasite; keep it visible in the free-parasite count.
                    parasite = copy.copy(parasite)
                    parasite.host_id = None
            shadow_parasites.append(parasite)

        cfg = self._resolve_config(config, result)
        hook = _policy_hook(self.profile, "compute_stats")
        if hook is not None:
            stats = hook(
                shadow_nuclei,
                shadow_parasites,
                shadow_borders,
                cfg,
            )
        else:
            per_host: dict[int, int] = {}
            included = 0
            for parasite in shadow_parasites:
                if self._is_host_assignable(parasite) and parasite.host_id is not None:
                    included += 1
                    per_host[int(parasite.host_id)] = (
                        per_host.get(int(parasite.host_id), 0) + 1
                    )
            stats = FieldStats(
                values={
                    "total_targets": len(shadow_parasites),
                    "included_targets": included,
                },
                per_host_counts=per_host,
            )
        result.stats = stats
        return stats

    def update_stats(
        self, result: Any, config: Optional[ConfigValues] = None
    ):
        """Refresh derived target count states and authoritative stats only.

        Border states and assignments are not recomputed here.  Excluded and
        discarded objects keep their class unchanged.
        """
        self._refresh_count_states(result, config)
        return self._compute_authoritative_stats(result, config)

    # -------------------------------------------------------------- association

    def cluster_excluded_target_ids(self, result: Any) -> frozenset[int]:
        """Return target IDs that must stay out of the spatial cluster graph.

        Only targets without a current place in it: discarded, explicitly
        unassigned, locked orphans, and explicit links to a discarded nucleus.
        """
        excluded: set[int] = {
            int(v) for v in self.unassigned_targets | self.discarded_targets
        }
        for p in getattr(result, "targets", ()):
            target_id = int(p.id)
            if (p.host_id is None and target_id in self.locked_targets) or (
                p.host_id in self.discarded_hosts
                and target_id in self.explicit_owner_targets
            ):
                excluded.add(target_id)
        return frozenset(excluded)

    def whole_cluster_target_ids(
        self, result: Any, selected_ids: set[int]
    ) -> frozenset[int]:
        """IDs belonging to clusters whose every member is in ``selected_ids``."""
        whole: set[int] = set()
        for group in self.cluster_contour_groups(result):
            ids = {int(m.id) for m in group}
            if ids <= selected_ids:
                whole |= ids
        return frozenset(whole)

    def find_split_family(self, target_id: int) -> Optional[tuple[int, int]]:
        """Return ``(family_idx, part_idx)`` for ``target_id``, or None."""
        tid = int(target_id)
        for fam_idx, family in enumerate(self.split_families):
            for part_idx, part in enumerate(family):
                if tid in part:
                    return fam_idx, part_idx
        return None

    def split_family_target_ids(self) -> set[int]:
        """Return all target IDs currently belonging to any split family."""
        ids: set[int] = set()
        for family in self.split_families:
            for part in family:
                ids.update(int(tid) for tid in part)
        return ids

    def _remove_target_from_split_families(self, target_id: int) -> bool:
        """Remove ``target_id`` from its split family, dissolving what is left over."""
        tid = int(target_id)
        if not self.split_families:
            return False
        changed = False
        updated: list[list[list[int]]] = []
        for family in self.split_families:
            new_parts: list[list[int]] = []
            for part in family:
                if tid in part:
                    changed = True
                    remaining = [int(v) for v in part if int(v) != tid]
                    if remaining:
                        new_parts.append(remaining)
                else:
                    new_parts.append([int(v) for v in part])
            if len(new_parts) >= 2 or (len(family) == 1 and new_parts):
                updated.append(new_parts)
        if changed:
            self.split_families = _canonicalize_split_families(updated)
        return changed

    def split_targets(self, result: Any, selected_ids: Any) -> bool:
        """Split part of one visible cluster outline; nobody changes owner."""
        sel_ids = _normalize_target_id_selection(selected_ids)
        if not sel_ids:
            raise ValueError("Select a non-empty subset of a cluster to split.")
        sel_set = set(sel_ids)
        discarded = {int(v) for v in self.discarded_targets}
        by_id = {
            int(t.id): t
            for t in getattr(result, "targets", ())
            if int(t.id) not in discarded
        }
        for tid in sel_ids:
            target = by_id.get(tid)
            if target is None:
                raise ValueError(f"Selected target {tid} is not active.")
            if not self._is_host_assignable(target):
                raise ValueError("Only host-assignable targets can be split.")

        fam_positions = {self.find_split_family(tid) for tid in sel_ids}
        if None not in fam_positions:
            if len(fam_positions) != 1:
                raise ValueError(
                    "Cannot split members from different split-family parts."
                )
            fam_pos = next(iter(fam_positions))
            assert fam_pos is not None
            fam_idx, part_idx = fam_pos
            parent_ids = {
                int(v) for v in self.split_families[fam_idx][part_idx] if int(v) in by_id
            }
        elif len(fam_positions) > 1:
            raise ValueError(
                "Cannot split a mix of family members and non-family targets."
            )
        else:
            fam_idx = -1
            part_idx = -1
            cfg = self._resolve_config(None, result)
            matching = [
                group
                for group in self.cluster_groups(result, cfg)
                if any(int(m.id) in sel_set for m in group)
            ]
            if not matching:
                raise ValueError(
                    "Select members belonging to a single cluster to split."
                )
            if len(matching) > 1:
                raise ValueError(
                    "Cannot split members from multiple clusters at once."
                )
            # Tie subclusters share a spatial group but have their own outline.
            group_ids = {int(m.id) for m in matching[0]}
            owners = {by_id[tid].host_id for tid in sel_ids if tid in group_ids}
            if not sel_set.issubset(group_ids) or len(owners) != 1:
                raise ValueError(
                    "Cannot split members from multiple clusters at once."
                )
            owner = owners.pop()
            parent_ids = {int(m.id) for m in matching[0] if m.host_id == owner}

        if sel_set == parent_ids:
            raise ValueError(
                "Select a proper subset of the cluster (not the entire cluster)."
            )
        part_a = sorted(sel_set)
        part_b = sorted(parent_ids - sel_set)

        # Pin current owners (also of the sibling subclusters and parts) so that
        # splitting never moves or orphans anything.
        keep_ids = (
            {int(tid) for part in self.split_families[fam_idx] for tid in part}
            if fam_idx >= 0
            else group_ids
        )
        for tid in sorted(keep_ids & by_id.keys()):
            target = by_id[tid]
            if target.host_id is not None:
                self._set_manual_owner(tid, target, target.class_id, int(target.host_id))

        if fam_idx >= 0:
            new_family = [
                list(p)
                for idx, p in enumerate(self.split_families[fam_idx])
                if idx != part_idx
            ]
            new_family.extend([part_a, part_b])
            updated = [
                new_family if idx == fam_idx else list(f)
                for idx, f in enumerate(self.split_families)
            ]
        else:
            updated = list(self.split_families) + [[part_a, part_b]]
        self.split_families = _canonicalize_split_families(updated)
        return True

    def merge_split_family(self, result: Any, selected_ids: Any) -> bool:
        """Join the clusters and loose parasites of ``selected_ids`` into one.

        The joined cluster takes the owner with most members (on equal counts,
        the selected mark's, then the nearest); with no owner at all, the
        nearest nucleus.
        """
        sel_ids = _normalize_target_id_selection(selected_ids)
        discarded = {int(v) for v in self.discarded_targets}
        by_id = {
            int(t.id): t
            for t in getattr(result, "targets", ())
            if int(t.id) not in discarded
        }
        for tid in sel_ids:
            target = by_id.get(tid)
            if target is None:
                raise ValueError(f"Selected target {tid} is not active.")
            if not self._is_host_assignable(target):
                raise ValueError("Only host-assignable targets can be joined.")

        # Selecting one member brings its whole cluster or split family.
        units = [
            {int(m.id) for m in group}
            for group in self.cluster_contour_groups(result)
        ]
        units += [
            {int(tid) for part in family for tid in part}
            for family in self.split_families
        ]
        union = set(sel_ids)
        for unit in units:
            if unit & set(sel_ids):
                union |= unit
        union &= by_id.keys()
        if len(union) < 2:
            raise ValueError("Select at least two amastigotes to join.")
        members = [(tid, by_id[tid]) for tid in sorted(union)]

        hosts = {
            int(h.id): h
            for h in (*result.hosts, *getattr(result, "border_hosts", ()))
            if int(h.id) not in self.discarded_hosts
        }

        def _distance(host_id: int) -> float:
            host = hosts[host_id]
            return min(distance_to_host_boundary(t.x, t.y, host) for _, t in members)

        sizes = Counter(
            int(t.host_id) for _, t in members if t.host_id in hosts
        )
        owner: Optional[int] = None
        if sizes:
            selected = {by_id[tid].host_id for tid in sel_ids}
            owner = max(
                sizes, key=lambda h: (sizes[h], h in selected, -_distance(h))
            )
            if owner in self.locked_hosts and sizes[owner] < len(members):
                raise ValueError("The target nucleus is locked.")
        else:
            free = [
                h
                for h in hosts
                if h not in self.locked_hosts and h not in self.excluded_hosts
            ]
            if free:
                owner = min(free, key=_distance)

        if owner is not None:
            for tid, target in members:
                class_id = self._manual_assignment_class(target.class_id)
                if class_id is not None:
                    self._set_manual_owner(tid, target, class_id, owner)
        # Units are whole, so a family is either inside the union or apart from it.
        self.split_families = _canonicalize_split_families(
            [
                *(
                    family
                    for family in self.split_families
                    if not any(union.intersection(part) for part in family)
                ),
                [sorted(union)],
            ]
        )
        return True

    def _sync_split_families(
        self,
        expanded_families: Any,
        writeback_ids: Optional[set[int]] = None,
    ) -> None:
        """Persist newly attached candidates without orphaning original parts."""
        if not self.split_families or not expanded_families:
            return
        all_original_ids = self.split_family_target_ids()
        allowed = (
            None
            if writeback_ids is None
            else {int(value) for value in writeback_ids}
        )
        updated: list[list[list[int]]] = []
        for original in self.split_families:
            original_ids = {
                int(tid) for part in original for tid in part
            }
            best_family = None
            best_overlap = 0
            for family in expanded_families:
                family_ids = {
                    int(tid) for part in family for tid in part
                }
                overlap = len(original_ids & family_ids)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_family = family
            if best_family is None or best_overlap == 0:
                updated.append([list(part) for part in original])
                continue
            new_parts: list[list[int]] = []
            for part in original:
                part_ids = {int(tid) for tid in part}
                additions: set[int] = set()
                for family_part in best_family:
                    family_ids = {int(tid) for tid in family_part}
                    if not (family_ids & part_ids):
                        continue
                    for tid in family_ids:
                        tid_int = int(tid)
                        if tid_int in all_original_ids:
                            continue
                        if allowed is not None and tid_int not in allowed:
                            continue
                        additions.add(tid_int)
                new_parts.append(sorted(part_ids | additions))
            updated.append(new_parts)
        self.split_families = _canonicalize_split_families(updated)

    def cluster_groups(
        self,
        result: Any,
        config: Optional[ConfigValues] = None,
    ) -> list[list[Any]]:
        """Return current automatic spatial clusters (>=2) via the active profile."""
        discarded_hosts = {int(v) for v in self.discarded_hosts}
        discarded_targets = {int(v) for v in self.discarded_targets}
        active_hosts = [
            h for h in getattr(result, "hosts", ()) if int(h.id) not in discarded_hosts
        ]
        active_targets = [
            t
            for t in getattr(result, "targets", ())
            if int(t.id) not in discarded_targets
        ]
        locked_hosts = {int(v) for v in self.locked_hosts}
        pinned = {int(v) for v in self.explicit_owner_targets | self.locked_targets}
        pinned.update(int(t.id) for t in active_targets if t.host_id in locked_hosts)
        return self._spatial_clusters(
            active_targets,
            active_hosts,
            self._resolve_config(config, result),
            excluded=self.cluster_excluded_target_ids(result)
            | self.split_family_target_ids(),
            pinned=pinned,
        )

    def _spatial_clusters(
        self,
        targets: list[Any],
        hosts: list[Any],
        config: ConfigValues,
        *,
        excluded: frozenset[int],
        pinned: set[int],
    ) -> list[list[Any]]:
        associator = getattr(
            getattr(self.profile, "strategies", None), "associator", None
        )
        group_fn = getattr(associator, "cluster_groups", None)
        if group_fn is None:
            return []
        return list(
            group_fn(
                targets,
                hosts,
                config,
                excluded_target_ids=excluded,
                pinned_target_ids=frozenset(pinned),
            )
        )

    def cluster_contour_groups(
        self,
        result: Any,
        config: Optional[ConfigValues] = None,
    ) -> list[list[Any]]:
        """Return cluster/subcluster groups (>=2) for contour rendering."""
        contour_groups: list[list[Any]] = []
        for group in self.cluster_groups(result, config):
            distinct_hosts = {m.host_id for m in group}
            if len(distinct_hosts) <= 1:
                if len(group) >= 2:
                    contour_groups.append(group)
            else:
                by_host: dict[Optional[int], list[Any]] = {}
                for m in group:
                    by_host.setdefault(m.host_id, []).append(m)
                for sub in by_host.values():
                    if len(sub) >= 2:
                        contour_groups.append(sub)
        if self.split_families:
            discarded = {int(v) for v in self.discarded_targets}
            by_id = {
                int(t.id): t
                for t in getattr(result, "targets", ())
                if int(t.id) not in discarded
            }
            for family in self.split_families:
                for part in family:
                    members = [
                        by_id[int(tid)]
                        for tid in part
                        if int(tid) in by_id
                        and self._is_host_assignable(by_id[int(tid)])
                    ]
                    if len(members) >= 2:
                        contour_groups.append(members)
        return contour_groups

    def cluster_link_anchors(
        self,
        result: Any,
        config: Optional[ConfigValues] = None,
    ) -> list[LinkAnchor]:
        """Return one deterministic link anchor per assignment unit.

        Units are: spatial cluster (>=2), tie subcluster, each manual split
        family part (even singleton), and each assigned singleton.  Orphans,
        unassigned targets, and non-assignable targets (host_id is None) are
        omitted.  Anchors use the arithmetic unweighted mean of member centers
        as start and the owning host center as end.
        """
        host_map = {
            int(h.id): h
            for h in (
                *getattr(result, "hosts", ()),
                *getattr(result, "border_hosts", ()),
            )
        }
        if not host_map:
            return []
        discarded_targets = {int(v) for v in self.discarded_targets}
        active_targets = [
            t
            for t in getattr(result, "targets", ())
            if int(t.id) not in discarded_targets
        ]
        by_id = {int(t.id): t for t in active_targets}
        anchors: list[LinkAnchor] = []
        grouped_ids: set[int] = set()

        def _emit_unit(members: list[Any]) -> None:
            if not members:
                return
            by_host: dict[int, list[Any]] = {}
            for m in members:
                hid = m.host_id
                if hid is None:
                    continue
                hid_int = int(hid)
                if hid_int not in host_map:
                    continue
                by_host.setdefault(hid_int, []).append(m)
            for hid_int, sub in by_host.items():
                host = host_map[hid_int]
                n = len(sub)
                sx = sum(float(m.x) for m in sub) / n
                sy = sum(float(m.y) for m in sub) / n
                mids = tuple(sorted(int(m.id) for m in sub))
                anchors.append(
                    LinkAnchor(
                        start_x=sx,
                        start_y=sy,
                        end_x=float(host.x),
                        end_y=float(host.y),
                        host_id=hid_int,
                        member_ids=mids,
                    )
                )

        # 1. Automatic spatial clusters / tie subclusters.
        for group in self.cluster_groups(result, config):
            for m in group:
                grouped_ids.add(int(m.id))
            _emit_unit(list(group))

        # 2. Manual split family parts (even singletons).
        if self.split_families:
            for family in self.split_families:
                for part in family:
                    members = [
                        by_id[int(tid)]
                        for tid in part
                        if int(tid) in by_id
                        and self._is_host_assignable(by_id[int(tid)])
                    ]
                    for m in members:
                        grouped_ids.add(int(m.id))
                    _emit_unit(members)

        # 3. Assigned singletons.
        for t in active_targets:
            tid = int(t.id)
            if tid in grouped_ids:
                continue
            if not self._is_host_assignable(t):
                continue
            _emit_unit([t])

        anchors.sort(key=lambda a: (a.host_id, a.member_ids))
        return anchors

    def _associate(
        self,
        result: Any,
        hosts: list[HostObject],
        targets: list[TargetObject],
        config: ConfigValues,
        *,
        labels: Optional[np.ndarray],
        borders: list[HostObject],
        shape: Optional[tuple[int, int]],
        excluded_target_ids: Optional[frozenset[int]] = None,
    ) -> AssociationResult:
        field = LoadedField(
            image_set=getattr(result, "image_set", None),
            channels={},
        )
        empty_diag = StageDiagnostics(stage_id="review", duration_ms=0.0)
        return self.profile.strategies.associator.associate(
            field,
            HostDetectionResult(
                hosts=hosts,
                border_hosts=borders,
                labels=labels,
                diagnostics=empty_diag,
            ),
            TargetClassificationResult(
                targets=targets,
                diagnostics=empty_diag,
                excluded_target_ids=excluded_target_ids,
                split_families=tuple(
                    tuple(tuple(int(tid) for tid in part) for part in family)
                    for family in self.split_families
                ),
            ),
            config,
        )

    def _association_labels(
        self, result: Any, config: ConfigValues, shape: Optional[tuple[int, int]]
    ) -> Optional[np.ndarray]:
        if result.host_labels is not None:
            labels = self.copy_active_nuclei_labels(result.host_labels)
        elif shape is not None:
            raster = rasterize_nuclei_labels(
                result.hosts, result.border_hosts, shape, config
            )
            if raster is None:
                return None
            labels = self.copy_active_nuclei_labels(raster)
        else:
            return None

        active_ids = {
            int(n.id)
            for n in result.hosts
            if int(n.id) not in self.discarded_hosts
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
            raster = rasterize_polygon_crop(points, labels.shape)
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
        config: Optional[ConfigValues] = None,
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
        cfg = self._resolve_config(config, result)
        writeback_ids = parasite_ids
        border_write_ids = border_ids if writeback_ids is not None else None
        if writeback_ids is None:
            result.applied_config = copy.deepcopy(cfg)
        shape = field_shape(result)
        discarded_hosts = set(self.discarded_hosts)
        discarded_targets = set(self.discarded_targets)
        locked_hosts = set(self.locked_hosts)
        locked_targets = set(self.locked_targets)

        active_nuclei = [
            n for n in result.hosts if int(n.id) not in discarded_hosts
        ]
        active_parasites = [
            p for p in result.targets if int(p.id) not in discarded_targets
        ]
        orig_parasites = {int(p.id): p for p in active_parasites}
        orig_manual = {int(p.id): bool(p.manual) for p in active_parasites}
        # An existing manual owner link from the input/previous edit is an
        # explicit pin; auto-selected owners are written back with manual=False.
        explicit_owner_ids = set(self.explicit_owner_targets) | {
            int(p.id)
            for p in active_parasites
            if bool(p.manual)
            and not bool(p.flagellated)
            and p.host_id is not None
            and int(p.id) not in self.unassigned_targets
        }

        explicit_unassigned = {
            int(p.id)
            for p in active_parasites
            if self._is_host_assignable(p) and int(p.id) in self.unassigned_targets
        }
        locked_unassigned = {
            int(p.id)
            for p in active_parasites
            if self._is_host_assignable(p)
            and p.host_id is None
            and int(p.id) in locked_targets
        }
        # Explicit editor links to a temporarily discarded host keep their
        # owner ID and are skipped during association and writeback until the
        # host is restored.
        explicit_discarded_host = {
            int(p.id)
            for p in active_parasites
            if int(p.id) in self.explicit_owner_targets
            and p.host_id in discarded_hosts
        }
        excluded_from_association = (
            explicit_unassigned | locked_unassigned | explicit_discarded_host
        )
        if self.split_families and excluded_from_association:
            active_family_ids = {int(p.id) for p in active_parasites}
            skipped_family_ids: set[int] = set()
            for family in self.split_families:
                for part in family:
                    part_active = {
                        int(tid)
                        for tid in part
                        if int(tid) in active_family_ids
                    }
                    if part_active & excluded_from_association:
                        skipped_family_ids.update(part_active)
            excluded_from_association |= skipped_family_ids

        association_labels = self._association_labels(result, cfg, shape)
        work_nuclei = [copy.deepcopy(n) for n in active_nuclei]
        for nucleus in work_nuclei:
            nucleus.contour_xy = None
        work_borders = [
            copy.deepcopy(b)
            for b in result.border_hosts
            if int(b.id) not in discarded_hosts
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
            frozen_member = original.host_id in locked_hosts
            frozen_parasite = int(work.id) in locked_targets
            explicit_owner = int(work.id) in explicit_owner_ids
            if frozen_member or frozen_parasite or explicit_owner:
                work.manual = True
                forced_manual_ids.add(int(work.id))

        # First pass identifies auto parasites that would newly enter a locked
        # nucleus.  A second pass computes the final deterministic border/R_mem
        # state after those parasites are redirected to unlocked hosts.
        cluster_excluded = self.cluster_excluded_target_ids(result)
        assoc = self._associate(
            result,
            work_nuclei,
            work_parasites,
            cfg,
            labels=association_labels,
            borders=work_borders,
            shape=shape,
            excluded_target_ids=cluster_excluded,
        )
        diag = assoc.diagnostics

        # A newcomer to a cluster that already belongs to a locked nucleus
        # inherits that owner instead of being redirected.
        inherited: set[int] = set()
        if locked_hosts:
            for group in self._spatial_clusters(
                work_parasites,
                [*work_nuclei, *work_borders],
                cfg,
                excluded=cluster_excluded | self.split_family_target_ids(),
                pinned=forced_manual_ids,
            ):
                pinned_hosts = {
                    m.host_id
                    for m in group
                    if int(m.id) in forced_manual_ids and m.host_id in locked_hosts
                }
                inherited.update(
                    int(m.id) for m in group if m.host_id in pinned_hosts
                )

        stolen = [
            work
            for work in work_parasites
            if work.host_id in locked_hosts
            and int(work.id) not in inherited
            and not (
                orig_parasites[int(work.id)].host_id
                == work.host_id
                and int(work.id) not in explicit_unassigned
                and orig_parasites[int(work.id)].host_id in locked_hosts
            )
        ]
        manual_after_redirection: dict[int, bool] = {}
        redirected_unassigned: dict[int, tuple[str, bool, Optional[float]]] = {}
        if stolen:
            unlocked_hosts = [
                copy.deepcopy(n)
                for n in active_nuclei
                if int(n.id) not in locked_hosts
            ]
            for nucleus in unlocked_hosts:
                nucleus.contour_xy = None
            unlocked_borders = [
                copy.deepcopy(b)
                for b in result.border_hosts
                if int(b.id) not in locked_hosts
                and int(b.id) not in discarded_hosts
            ]
            for blocker in unlocked_borders:
                blocker.contour_xy = None
            unlocked_labels: Optional[np.ndarray]
            if association_labels is not None:
                unlocked_labels = association_labels.copy()
                for nucleus_id in locked_hosts:
                    unlocked_labels[unlocked_labels == int(nucleus_id)] = 0
            else:
                unlocked_labels = None
            self._associate(
                result,
                unlocked_hosts,
                stolen,
                cfg,
                labels=unlocked_labels,
                borders=unlocked_borders,
                shape=shape,
                excluded_target_ids=cluster_excluded,
            )
            for work in stolen:
                work_id = int(work.id)
                manual_after_redirection[work_id] = bool(work.manual)
                if work.host_id is None:
                    redirected_unassigned[work_id] = (
                        str(work.class_id or ""),
                        bool(work.flagellated),
                        work.distance_to_host,
                    )
                # Preserve the redirected owner/kind on the final full pass.
                work.manual = True
            assoc = self._associate(
                result,
                work_nuclei,
                work_parasites,
                cfg,
                labels=association_labels,
                borders=work_borders,
                shape=shape,
                excluded_target_ids=cluster_excluded,
            )
            diag = assoc.diagnostics
            for work in work_parasites:
                redirect = redirected_unassigned.get(int(work.id))
                if redirect is None:
                    continue
                class_id, flagellated, distance = redirect
                work.class_id = class_id
                work.flagellated = flagellated
                work.host_id = None
                work.distance_to_host = distance
                work.manual = True

        # Locked membership is closed: restore any member that production
        # association dropped or redirected (for example after R_mem changes).
        for work in work_parasites:
            original = orig_parasites[int(work.id)]
            if original.host_id in locked_hosts:
                work.class_id = original.class_id
                work.flagellated = bool(original.flagellated)
                work.host_id = original.host_id
                work.manual = True

        # A manually chosen kind is preserved even when production reassigns an
        # ownerless target; only explicit owners pin links.
        for work in work_parasites:
            parasite_id = int(work.id)
            if parasite_id not in self.manual_kind_targets:
                continue
            original = orig_parasites[parasite_id]
            work.class_id = original.class_id
            work.flagellated = bool(original.flagellated)
            if work.flagellated or not self._is_assignable(original.class_id):
                work.host_id = None

        self._sync_split_families(
            getattr(assoc, "split_families", ()), writeback_ids
        )

        # Derived border fields mirror production association, but locked
        # nuclei keep their frozen border fields/inclusion.  Scoped association
        # leaves shared field diagnostics and kept nucleus border flags
        # untouched; a regional merge may derive fields for newly added IDs.
        if writeback_ids is None or border_write_ids is not None:
            if shape is not None:
                height, width = shape
                for nucleus in result.hosts:
                    nucleus_id = int(nucleus.id)
                    if (
                        writeback_ids is not None
                        and nucleus_id not in border_write_ids
                    ):
                        continue
                    if nucleus_id in discarded_hosts or nucleus_id in locked_hosts:
                        continue
                    edge = edge_distance(
                        float(nucleus.x), float(nucleus.y), width, height
                    )
                    nucleus.border_state = "in" if edge >= diag.r_mem_px else "out"
                    unknown, reason = self._border_uncertainty(nucleus, result, cfg)
                    nucleus.membrane_unknown = unknown
                    nucleus.uncertainty_reason = reason
                for blocker in result.border_hosts:
                    blocker_id = int(blocker.id)
                    if (
                        writeback_ids is not None
                        and blocker_id not in border_write_ids
                    ):
                        continue
                    if (
                        blocker_id in discarded_hosts
                        or blocker_id in locked_hosts
                    ):
                        continue
                    edge = edge_distance(
                        float(blocker.x), float(blocker.y), width, height
                    )
                    blocker.border_state = "in" if edge >= diag.r_mem_px else "out"
                    unknown, reason = self._border_uncertainty(blocker, result, cfg)
                    blocker.membrane_unknown = unknown
                    blocker.uncertainty_reason = reason
            else:
                for nucleus in result.hosts:
                    nucleus_id = int(nucleus.id)
                    if (
                        writeback_ids is not None
                        and nucleus_id not in border_write_ids
                    ):
                        continue
                    if (
                        nucleus_id in discarded_hosts
                        or nucleus_id in locked_hosts
                    ):
                        continue
                    nucleus.border_state = "in"
                    nucleus.membrane_unknown = False
                    nucleus.uncertainty_reason = None
                for blocker in result.border_hosts:
                    blocker_id = int(blocker.id)
                    if (
                        writeback_ids is not None
                        and blocker_id not in border_write_ids
                    ):
                        continue
                    if (
                        blocker_id in discarded_hosts
                        or blocker_id in locked_hosts
                    ):
                        continue
                    blocker.border_state = "out"
                    blocker.membrane_unknown = False
                    blocker.uncertainty_reason = None

        if writeback_ids is None:
            apply_association_diagnostics(result, diag)

        work_by_id = {int(p.id): p for p in work_parasites}
        for parasite in result.targets:
            parasite_id = int(parasite.id)
            if parasite_id in discarded_targets:
                continue
            if writeback_ids is not None and parasite_id not in writeback_ids:
                continue
            if parasite_id in explicit_unassigned:
                parasite.host_id = None
                continue
            if parasite_id in locked_unassigned:
                continue
            work = work_by_id.get(parasite_id)
            if work is None:
                continue
            parasite.class_id = work.class_id
            parasite.flagellated = bool(work.flagellated)
            parasite.host_id = work.host_id
            parasite.distance_to_host = work.distance_to_host
            if parasite_id in manual_after_redirection:
                parasite.manual = manual_after_redirection[parasite_id]
            elif parasite_id in forced_manual_ids:
                parasite.manual = orig_manual[parasite_id]
            else:
                parasite.manual = bool(work.manual)
            parasite.count_state = work.count_state
            parasite.membrane_unknown = work.membrane_unknown
            parasite.uncertainty_reason = work.uncertainty_reason
            parasite.in_cluster = bool(work.in_cluster)

        stats = self.update_stats(result)
        if writeback_ids is None:
            self.pending_edits = 0
        return stats

    def is_empty(self) -> bool:
        """Return True when this review state holds no decisions or watermarks."""
        return self == ReviewState(profile=self.profile)
