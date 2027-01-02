"""Headless review operations shared by the GUI and future frontends.

``ReviewService`` owns recomputation, redetection, contour editing, pending
bookkeeping, and undo snapshots.  It knows nothing about Qt or concrete
assay profiles; profile-specific decisions live in the profile review policy.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np
from skimage.measure import regionprops

from ..core.api import (
    ConfigSchema,
    ConfigValues,
    HostObject,
    ImageSet,
    StageDetections,
    detect_image_stages,
)
from .session import ReviewedField
from .state import ReviewState

UNDO_LIMIT = 40

Selection = tuple[str, int]
SelectionInput = Any
Detector = Callable[..., Any]


@dataclass
class EditOutcome:
    changed: bool = False
    message: Optional[str] = None
    error: Optional[str] = None
    created_state_removed: bool = False
    pushed_undo: bool = False
    rolled_back: bool = False
    stats: Any = None


@dataclass
class RecomputeOutcome:
    changed: bool = False
    ran: bool = False
    message: Optional[str] = None
    error: Optional[str] = None
    blocked: bool = False
    created_state_removed: bool = False
    pushed_undo: bool = False
    reschedule_auto: bool = False
    rolled_back: bool = False
    stats: Any = None


def _normalize_contour(contour: Any) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for point in contour or []:
        if hasattr(point, "x") and callable(point.x):
            x, y = float(point.x()), float(point.y())
        else:
            x, y = float(point[0]), float(point[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("contour contains a non-finite coordinate")
        points.append((x, y))
    if len(points) < 3:
        raise ValueError("contour needs at least 3 points")
    return points


def _polygon_area_centroid(
    points: list[tuple[float, float]],
) -> tuple[float, float, float]:
    if len(points) < 3:
        return 0.0, 0.0, 0.0
    arr = np.asarray(points, dtype=np.float64)
    x = arr[:, 0]
    y = arr[:, 1]
    nx = np.roll(x, -1)
    ny = np.roll(y, -1)
    cross = x * ny - nx * y
    signed_twice = float(cross.sum())
    signed_area = 0.5 * signed_twice
    if abs(signed_area) <= 1e-9:
        return 0.0, float(x.mean()), float(y.mean())
    cx = float(((x + nx) * cross).sum() / (3.0 * signed_twice))
    cy = float(((y + ny) * cross).sum() / (3.0 * signed_twice))
    return abs(signed_area), cx, cy


def _same_closed_polygons(
    first: list[tuple[float, float]],
    second: list[tuple[float, float]],
    tolerance: float = 1e-3,
) -> bool:
    if len(first) != len(second):
        return False
    n = len(first)
    tol2 = tolerance * tolerance

    def _matches(seq: list[tuple[float, float]]) -> bool:
        for start in range(n):
            bx0, by0 = seq[start]
            ax0, ay0 = first[0]
            if (ax0 - bx0) ** 2 + (ay0 - by0) ** 2 > tol2:
                continue
            if all(
                (first[i][0] - seq[(start + i) % n][0]) ** 2
                + (first[i][1] - seq[(start + i) % n][1]) ** 2
                <= tol2
                for i in range(1, n)
            ):
                return True
        return False

    return _matches(second) or _matches(list(reversed(second)))


def _normalize_selections(selections: SelectionInput) -> tuple[Selection | None, ...]:
    if selections is None:
        return (None,)
    if isinstance(selections, (list, tuple)):
        if len(selections) == 2 and isinstance(selections[0], str):
            return (tuple(selections),)  # type: ignore[return-value]
        return tuple(selections)
    return (selections,)


def _stage_attr(stages: Any, *names: str) -> Any:
    for name in names:
        if hasattr(stages, name):
            return getattr(stages, name)
    return None


def _diagnostics_signature(value: Any) -> Any:
    """Drop volatile timing so no-op recomputes do not look like edits."""
    if isinstance(value, dict):
        return {key: _diagnostics_signature(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_diagnostics_signature(item) for item in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict) and hasattr(value, "stage_id"):
        payload = dict(to_dict())
        payload.pop("duration_ms", None)
        return _diagnostics_signature(payload)
    return value


class ReviewService:
    """Profile-agnostic controller for review operations on one session."""

    def __init__(
        self,
        profile: Any,
        config: Optional[ConfigValues] = None,
        *,
        detector: Optional[Detector] = None,
    ) -> None:
        self.profile = profile
        self.config = config
        self.detector = detector
        self.undo_limit = UNDO_LIMIT
        self._undo_stacks: dict[int, list[dict[str, Any]]] = {}

    # --------------------------------------------------------------- config

    @property
    def schema(self) -> ConfigSchema:
        schema = getattr(self.profile, "config_schema", None)
        if schema is None:
            schema = getattr(self.profile, "schema", None)
        return schema

    def set_config(self, config: Optional[ConfigValues]) -> None:
        self.config = config

    def _effective_config(self, field_obj: ReviewedField) -> ConfigValues:
        cfg = field_obj.applied_config or self.config
        if cfg is None:
            schema = self.schema
            if schema is None:
                raise ValueError("ReviewService requires a profile config schema")
            cfg = ConfigValues.defaults(schema)
        return cfg

    def field_config(self, field_obj: ReviewedField) -> ConfigValues:
        return self._effective_config(field_obj)

    # ---------------------------------------------------------------- state

    def state_for(self, field_obj: ReviewedField) -> ReviewState:
        state = field_obj.review_state
        if state is None:
            state = ReviewState.from_unreviewed(self.profile, field_obj.targets)
            field_obj.review_state = state
        return state

    def pending(self, field_obj: ReviewedField) -> int:
        state = field_obj.review_state
        return int(state.pending_edits) if state is not None else 0

    def open_session(self, session: Any) -> None:
        self._undo_stacks.clear()
        config = getattr(session, "config", None)
        if isinstance(config, ConfigValues):
            self.config = config
        session_config = config if isinstance(config, ConfigValues) else None
        for field_obj in getattr(session, "results", ()):
            state = self.state_for(field_obj)
            if field_obj.reviewed and state is not None:
                effective = field_obj.applied_config or session_config or self.config
                if effective is not None:
                    state.update_stats(field_obj, effective)

    # ---------------------------------------------------------------- undo

    def reset_undo(self) -> None:
        self._undo_stacks.clear()

    def _push_undo(self, field_obj: ReviewedField, snapshot: dict[str, Any]) -> None:
        stack = self._undo_stacks.setdefault(id(field_obj), [])
        stack.append(snapshot)
        if len(stack) > self.undo_limit:
            stack.pop(0)

    def can_undo(self, field_obj: ReviewedField) -> bool:
        return bool(self._undo_stacks.get(id(field_obj)))

    def undo(
        self,
        field_obj: ReviewedField,
        *,
        blocked: bool = False,
        from_canvas: bool = False,
    ) -> bool:
        stack = self._undo_stacks.get(id(field_obj))
        if not stack:
            return False
        if blocked and not from_canvas:
            return False
        snapshot = stack.pop()
        self._restore_snapshot(field_obj, snapshot)
        return True

    def _snapshot(self, field_obj: ReviewedField) -> dict[str, Any]:
        return {
            "hosts": copy.deepcopy(field_obj.hosts),
            "border_hosts": copy.deepcopy(field_obj.border_hosts),
            "targets": copy.deepcopy(field_obj.targets),
            "stats": copy.deepcopy(field_obj.stats),
            "host_labels": field_obj.host_labels,
            "reviewed": bool(field_obj.reviewed),
            "r_mem_px": float(field_obj.r_mem_px),
            "reference_info": copy.deepcopy(field_obj.reference_info),
            "border_eval_state": str(field_obj.border_eval_state),
            "membrane_unknown": bool(field_obj.membrane_unknown),
            "border_warning": field_obj.border_warning,
            "image_width": int(field_obj.image_width),
            "image_height": int(field_obj.image_height),
            "review_state": copy.deepcopy(field_obj.review_state),
            "applied_config": copy.deepcopy(field_obj.applied_config),
            "diagnostics": copy.deepcopy(field_obj.diagnostics),
            "provenance": copy.deepcopy(field_obj.provenance),
        }

    def _restore_snapshot(
        self, field_obj: ReviewedField, snapshot: dict[str, Any]
    ) -> None:
        field_obj.hosts = snapshot["hosts"]
        field_obj.border_hosts = snapshot["border_hosts"]
        field_obj.targets = snapshot["targets"]
        field_obj.stats = snapshot["stats"]
        field_obj.host_labels = snapshot["host_labels"]
        field_obj.reviewed = snapshot["reviewed"]
        field_obj.r_mem_px = snapshot["r_mem_px"]
        field_obj.reference_info = snapshot["reference_info"]
        field_obj.border_eval_state = snapshot["border_eval_state"]
        field_obj.membrane_unknown = snapshot["membrane_unknown"]
        field_obj.border_warning = snapshot["border_warning"]
        field_obj.image_width = snapshot["image_width"]
        field_obj.image_height = snapshot["image_height"]
        field_obj.review_state = snapshot["review_state"]
        field_obj.applied_config = snapshot["applied_config"]
        field_obj.result.diagnostics = snapshot["diagnostics"]
        field_obj.result.provenance = snapshot["provenance"]

    def _result_differs(
        self, snapshot: dict[str, Any], field_obj: ReviewedField
    ) -> bool:
        return (
            snapshot["hosts"] != field_obj.hosts
            or snapshot["border_hosts"] != field_obj.border_hosts
            or snapshot["targets"] != field_obj.targets
            or snapshot["stats"] != field_obj.stats
            or snapshot["host_labels"] is not field_obj.host_labels
            or snapshot["reviewed"] != bool(field_obj.reviewed)
            or snapshot["r_mem_px"] != float(field_obj.r_mem_px)
            or snapshot["reference_info"] != field_obj.reference_info
            or snapshot["border_eval_state"] != str(field_obj.border_eval_state)
            or snapshot["membrane_unknown"] != bool(field_obj.membrane_unknown)
            or snapshot["border_warning"] != field_obj.border_warning
            or snapshot["image_width"] != int(field_obj.image_width)
            or snapshot["image_height"] != int(field_obj.image_height)
            or snapshot["applied_config"] != field_obj.applied_config
            or _diagnostics_signature(snapshot["diagnostics"])
            != _diagnostics_signature(field_obj.diagnostics)
            or snapshot["provenance"] != field_obj.provenance
        )

    def _snapshot_differs(
        self,
        snapshot: dict[str, Any],
        field_obj: ReviewedField,
        state: Optional[ReviewState],
    ) -> bool:
        previous = snapshot["review_state"]
        if previous is None:
            if state is not None and not state.is_empty():
                return True
        elif state != previous:
            return True
        return self._result_differs(snapshot, field_obj)

    def _record_edit(
        self, field_obj: ReviewedField, snapshot: dict[str, Any]
    ) -> EditOutcome:
        state = self.state_for(field_obj)
        state.pending_edits = int(state.pending_edits) + 1
        field_obj.reviewed = False
        self._push_undo(field_obj, snapshot)
        return EditOutcome(
            changed=True,
            pushed_undo=True,
            stats=field_obj.stats,
        )

    # --------------------------------------------------------- transactions

    def apply_transaction(
        self,
        field_obj: ReviewedField,
        command: str,
        selections: SelectionInput = None,
        payload: Any = None,
        *,
        blocked: bool = False,
    ) -> EditOutcome:
        if blocked:
            return EditOutcome(
                error="Finish or cancel the current gesture before editing.",
                stats=field_obj.stats,
            )
        snapshot = self._snapshot(field_obj)
        created_lazy = field_obj.review_state is None
        state = self.state_for(field_obj)
        ordered = _normalize_selections(selections)
        if command == "delete" and len(ordered) > 1:
            # Deleting selected targets can free a selected host for deletion.
            ordered = ordered[::-1]
        changed = False
        try:
            if command in {"split_cluster", "merge_clusters"}:
                atomic_selection = selections
                if state.apply(field_obj, command, atomic_selection, payload):
                    changed = True
            else:
                if len(ordered) > 1 and command in {"unassign", "unassign_host"}:
                    payload = state.whole_cluster_target_ids(
                        field_obj,
                        {oid for kind, oid in ordered if kind == "parasite"},
                    )
                for selection in ordered:
                    if state.apply(field_obj, command, selection, payload):
                        changed = True
            if changed:
                state.update_stats(field_obj)
        except Exception as exc:
            self._restore_snapshot(field_obj, snapshot)
            return EditOutcome(
                changed=False,
                error=str(exc),
                created_state_removed=created_lazy,
                rolled_back=True,
                stats=field_obj.stats,
            )
        if not changed:
            removed = False
            if created_lazy and field_obj.review_state is state and state.is_empty():
                field_obj.review_state = None
                removed = True
            message = (
                "No estimated territory to delete."
                if command == "delete_territory"
                else None
            )
            return EditOutcome(
                changed=False,
                message=message,
                created_state_removed=removed,
                stats=field_obj.stats,
            )
        return self._record_edit(field_obj, snapshot)

    # ---------------------------------------------------------- recompute

    def _run_operation(
        self,
        field_obj: ReviewedField,
        operation: Callable[[ReviewedField, ReviewState], None],
        *,
        automatic: bool = False,
        preserve_pending: bool = False,
        blocked: bool = False,
        undo_on_change: bool = True,
        auto_enabled: bool = True,
        from_canvas: bool = False,
        blocked_action: str = "recalculating",
        raise_on_error: bool = False,
    ) -> RecomputeOutcome:
        if automatic:
            if not auto_enabled or self.pending(field_obj) <= 0:
                return RecomputeOutcome(changed=False, ran=False)
            if blocked:
                return RecomputeOutcome(
                    changed=False, ran=False, blocked=True, reschedule_auto=False
                )
        elif blocked and not from_canvas:
            return RecomputeOutcome(
                changed=False,
                ran=False,
                blocked=True,
                error=(
                    "Finish or cancel the current canvas gesture/menu before "
                    f"{blocked_action}"
                ),
            )
        snapshot = self._snapshot(field_obj)
        created_lazy = field_obj.review_state is None
        state = self.state_for(field_obj)
        try:
            operation(field_obj, state)
        except Exception as exc:
            self._restore_snapshot(field_obj, snapshot)
            if raise_on_error:
                raise
            return RecomputeOutcome(
                changed=False,
                ran=False,
                error=f"Recalculation failed: {exc}",
                created_state_removed=created_lazy,
                reschedule_auto=preserve_pending,
                rolled_back=True,
                stats=field_obj.stats,
            )
        if not preserve_pending and state is not None:
            state.pending_edits = 0
        created_state_removed = False
        if (
            created_lazy
            and field_obj.review_state is state
            and state is not None
            and state.is_empty()
        ):
            field_obj.review_state = None
            created_state_removed = True
        changed = self._snapshot_differs(snapshot, field_obj, field_obj.review_state)
        pushed_undo = False
        if changed:
            if field_obj.reviewed:
                field_obj.reviewed = False
            if undo_on_change:
                self._push_undo(field_obj, snapshot)
                pushed_undo = True
        return RecomputeOutcome(
            changed=changed,
            ran=True,
            created_state_removed=created_state_removed,
            pushed_undo=pushed_undo,
            reschedule_auto=preserve_pending,
            stats=field_obj.stats,
        )

    def recalculate(
        self,
        field_obj: ReviewedField,
        *,
        automatic: bool = False,
        preserve_pending: bool = False,
        blocked: bool = False,
        undo_on_change: bool = False,
        auto_enabled: bool = True,
        from_canvas: bool = False,
        config: Optional[ConfigValues] = None,
        parasite_ids: Optional[set[int]] = None,
        record_lasso: bool = False,
        blocked_action: str = "recalculating",
        raise_on_error: bool = False,
    ) -> RecomputeOutcome:
        cfg = config if config is not None else self._effective_config(field_obj)

        def operation(res: ReviewedField, state: ReviewState) -> None:
            state.recalculate(res, cfg, parasite_ids=parasite_ids)
            if record_lasso:
                self._record_lasso_config(res, state, cfg)

        return self._run_operation(
            field_obj,
            operation,
            automatic=automatic,
            preserve_pending=preserve_pending,
            blocked=blocked,
            undo_on_change=undo_on_change,
            auto_enabled=auto_enabled,
            from_canvas=from_canvas,
            blocked_action=blocked_action,
            raise_on_error=raise_on_error,
        )

    def recalculate_selection(
        self,
        field_obj: ReviewedField,
        parasite_ids: set[int],
        *,
        config: Optional[ConfigValues] = None,
        blocked: bool = False,
    ) -> RecomputeOutcome:
        return self.recalculate(
            field_obj,
            config=config,
            parasite_ids=parasite_ids,
            preserve_pending=True,
            undo_on_change=True,
            blocked=blocked,
            record_lasso=True,
            blocked_action="recalculating",
        )

    def relink(
        self,
        field_obj: ReviewedField,
        *,
        blocked: bool = False,
    ) -> RecomputeOutcome:
        cfg = self._effective_config(field_obj)

        def operation(res: ReviewedField, state: ReviewState) -> None:
            state.recalculate(res, cfg)

        return self._run_operation(
            field_obj,
            operation,
            automatic=False,
            preserve_pending=False,
            blocked=blocked,
            undo_on_change=True,
            blocked_action="relinking",
        )

    # -------------------------------------------------------- redetection

    def _scope_runs(self, scope: Optional[str]) -> tuple[bool, bool]:
        if not scope:
            return True, True
        scope_id = str(scope).lower()
        channels = tuple(getattr(self.profile, "channels", ()) or ())
        required = {
            str(getattr(channel, "id", "")).lower()
            for channel in channels
            if bool(getattr(channel, "required", True))
        }
        if scope_id not in required:
            return True, True
        stages = tuple(getattr(self.profile, "stages", ()) or ())

        def kind_runs(kind: str) -> bool:
            matching = [s for s in stages if getattr(s, "strategy_kind", None) == kind]
            if not matching:
                return True
            for spec in matching:
                inputs = {
                    str(item).lower()
                    for item in (getattr(spec, "input_channels", ()) or ())
                }
                if not inputs or inputs <= {scope_id}:
                    return True
            return False

        return (
            kind_runs("host_detector"),
            kind_runs("target_detector") or kind_runs("target_classifier"),
        )

    def _default_detector(
        self,
        image_set: ImageSet,
        config: ConfigValues,
        *,
        host_stages: bool,
        target_stages: bool,
        expected_shape: Optional[tuple[int, int]],
    ) -> StageDetections:
        stages = tuple(getattr(self.profile, "stages", ()) or ())
        ids: list[str] = []
        for spec in stages:
            kind = getattr(spec, "strategy_kind", None)
            if kind == "host_detector" and host_stages:
                ids.append(spec.id)
            elif kind in ("target_detector", "target_classifier") and target_stages:
                ids.append(spec.id)
        if not ids:
            return StageDetections(
                hosts=None,
                border_hosts=None,
                host_labels=None,
                targets=None,
                image_shape=expected_shape,
            )
        detected = detect_image_stages(
            image_set,
            self.profile,
            config,
            stages=ids,
            expected_shape=expected_shape,
        )
        return StageDetections(
            hosts=list(detected.hosts) if host_stages else None,
            border_hosts=list(detected.border_hosts) if host_stages else None,
            host_labels=detected.host_labels if host_stages else None,
            targets=list(detected.targets) if target_stages else None,
            image_shape=detected.image_shape,
            diagnostics=detected.diagnostics,
            applied_config=detected.applied_config,
            provenance=detected.provenance,
        )

    def redetect_area(
        self,
        field_obj: ReviewedField,
        points: Sequence[tuple[float, float]],
        *,
        scope: Optional[str] = None,
        blocked: bool = False,
        config: Optional[ConfigValues] = None,
        detector: Optional[Detector] = None,
        preserve_pending: bool = True,
        undo_on_change: bool = True,
        blocked_action: str = "re-detecting",
        raise_on_error: bool = False,
    ) -> RecomputeOutcome:
        cfg = config if config is not None else self._effective_config(field_obj)
        host_stages, target_stages = self._scope_runs(scope)
        expected_shape = field_obj._image_shape()
        active_detector = detector or self.detector

        def operation(res: ReviewedField, state: ReviewState) -> None:
            if active_detector is not None:
                stages = active_detector(
                    res.image_set,
                    cfg,
                    host_stages=host_stages,
                    target_stages=target_stages,
                    expected_shape=expected_shape,
                )
            else:
                stages = self._default_detector(
                    res.image_set,
                    cfg,
                    host_stages=host_stages,
                    target_stages=target_stages,
                    expected_shape=expected_shape,
                )
            stage_shape = _stage_attr(stages, "image_shape")
            if stage_shape is None:
                raise ValueError("redetection did not return an image shape")
            mask = np.zeros(stage_shape, dtype=np.uint8)
            vertices = np.rint(np.asarray(points) * 256).astype(np.int32)
            cv2.fillPoly(mask, [vertices], 1, shift=8)
            fresh_hosts = _stage_attr(stages, "hosts", "nuclei")
            fresh_border = _stage_attr(stages, "border_hosts", "border_nuclei")
            fresh_labels = _stage_attr(stages, "host_labels", "nuclei_labels")
            fresh_targets = _stage_attr(stages, "targets", "parasites")
            state.merge_redetection(
                res,
                cfg,
                fresh_hosts=fresh_hosts,
                fresh_border_hosts=fresh_border,
                fresh_host_labels=fresh_labels,
                fresh_targets=fresh_targets,
                image_shape=stage_shape,
                region=mask.view(bool),
            )
            self._record_lasso_config(res, state, cfg)

        return self._run_operation(
            field_obj,
            operation,
            automatic=False,
            preserve_pending=preserve_pending,
            blocked=blocked,
            undo_on_change=undo_on_change,
            blocked_action=blocked_action,
            raise_on_error=raise_on_error,
        )

    # ------------------------------------------------------ config merge

    def _stage_merged_config(
        self,
        base: ConfigValues,
        desired: ConfigValues,
        *,
        update_host: bool,
        update_target: bool,
    ) -> ConfigValues:
        schema = self.schema
        if schema is None:
            raise ValueError("ReviewService requires a profile config schema")
        fields_by_stage = schema.fields_by_stage
        profile_stages = tuple(getattr(self.profile, "stages", ()) or ())

        def stage_ids(*kinds: str) -> tuple[str, ...]:
            return tuple(
                spec.id
                for spec in profile_stages
                if getattr(spec, "strategy_kind", None) in kinds
            )

        updates: dict[str, Any] = {}
        for stage_id in stage_ids("associator"):
            updates.update(
                {
                    spec.key: desired.values[spec.key]
                    for spec in fields_by_stage.get(stage_id, ())
                }
            )
        if update_host:
            for stage_id in stage_ids("host_detector"):
                updates.update(
                    {
                        spec.key: desired.values[spec.key]
                        for spec in fields_by_stage.get(stage_id, ())
                    }
                )
        if update_target:
            for stage_id in stage_ids("target_detector", "target_classifier"):
                updates.update(
                    {
                        spec.key: desired.values[spec.key]
                        for spec in fields_by_stage.get(stage_id, ())
                    }
                )
        return base.with_values(updates)

    def _record_lasso_config(
        self,
        field_obj: ReviewedField,
        state: ReviewState,
        requested: ConfigValues,
    ) -> None:
        base = self._effective_config(field_obj)
        recorded = self._stage_merged_config(
            base, requested, update_host=False, update_target=False
        )
        field_obj.applied_config = copy.deepcopy(recorded)

    def apply_redetection(
        self,
        field_obj: ReviewedField,
        *,
        fresh_nuclei: Optional[list[HostObject]] = None,
        fresh_border_nuclei: Optional[list[HostObject]] = None,
        fresh_nuclei_labels: Optional[np.ndarray] = None,
        fresh_parasites: Optional[list[Any]] = None,
        image_shape: Optional[tuple[int, int]] = None,
        blocked: bool = False,
        raise_on_error: bool = True,
    ) -> RecomputeOutcome:
        desired = self.config
        if desired is None:
            desired = self._effective_config(field_obj)
        base = field_obj.applied_config or desired

        def operation(res: ReviewedField, state: ReviewState) -> None:
            merged = self._stage_merged_config(
                base,
                desired,
                update_host=fresh_nuclei is not None,
                update_target=fresh_parasites is not None,
            )
            state.merge_redetection(
                res,
                merged,
                fresh_hosts=fresh_nuclei,
                fresh_border_hosts=fresh_border_nuclei,
                fresh_host_labels=fresh_nuclei_labels,
                fresh_targets=fresh_parasites,
                image_shape=image_shape,
            )
            res.applied_config = copy.deepcopy(merged)

        return self._run_operation(
            field_obj,
            operation,
            automatic=False,
            preserve_pending=False,
            blocked=blocked,
            undo_on_change=True,
            blocked_action="re-detecting",
            raise_on_error=raise_on_error,
        )

    # ---------------------------------------------------------- contours

    def _contour_params(
        self, config: ConfigValues
    ) -> Optional[dict[str, Any]]:
        policy = getattr(self.profile, "review_policy", None)
        merge_params = getattr(policy, "merge_host_params", None)
        if not callable(merge_params):
            return None
        return merge_params(config)

    @staticmethod
    def _contour_is_unchanged(
        host: HostObject, points: list[tuple[float, float]]
    ) -> bool:
        if host.contour_xy is not None:
            old = [(float(px), float(py)) for px, py in host.contour_xy]
            return _same_closed_polygons(old, points)
        area, cx, cy = _polygon_area_centroid(points)
        if area <= 0.0:
            return True
        return (
            abs(area - float(host.area)) <= 0.5
            and math.hypot(cx - float(host.x), cy - float(host.y)) <= 0.05
        )

    def _apply_contour_geometry(
        self,
        field_obj: ReviewedField,
        host: HostObject,
        points: list[tuple[float, float]],
    ) -> None:
        cfg = self._effective_config(field_obj)
        labels = field_obj.ensure_host_labels(cfg)
        if labels is None:
            raise ValueError("field has no label map shape")
        state = self.state_for(field_obj)
        labels = state.copy_active_nuclei_labels(labels)
        footprint = np.zeros(labels.shape, dtype=np.uint8)
        polygon = np.rint(np.asarray(points) * 256).astype(np.int32)
        cv2.fillPoly(footprint, [polygon], 1, shift=8)
        mask = (footprint != 0) & ((labels == 0) | (labels == int(host.id)))
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            raise ValueError("contour does not rasterize inside the image")
        area = int(xs.size)
        binary = mask.astype(np.uint8)
        solidity = float(regionprops(binary)[0].solidity)
        radius = math.sqrt(area / math.pi)
        params = self._contour_params(cfg)
        if host.id < 0 and params is not None:
            border_min_area = float(
                params.get("border_min_area", params.get("min_area", 0.0))
            )
            min_solidity = float(params.get("min_solidity", 0.0))
            if (
                area < border_min_area
                or solidity < min_solidity
                or cv2.connectedComponents(binary, connectivity=8)[0] != 2
            ):
                raise ValueError(
                    "Border contour must keep a single valid component; "
                    "use Discard if it is not a nucleus."
                )
            adjacent = cv2.dilate(binary, np.ones((3, 3), dtype=np.uint8))
            if np.any((adjacent != 0) & (labels < 0) & (labels != host.id)):
                raise ValueError("The contour would touch another border nucleus.")
            if "border_max_radius" in params:
                radius = min(radius, float(params["border_max_radius"]))
        labels[labels == host.id] = 0
        labels[mask] = host.id
        state.validate_nucleus_territories(labels, host.id)
        host.contour_xy = points
        host.manual = True
        host.x = float(xs.mean())
        host.y = float(ys.mean())
        host.area = area
        host.equiv_radius = radius
        host.solidity = solidity
        state.commit_nuclei_labels(field_obj, labels)

    def commit_contour(
        self,
        field_obj: ReviewedField,
        host_id: int,
        points: Sequence[tuple[float, float]],
        *,
        scope: Optional[str] = None,
        blocked: bool = False,
    ) -> EditOutcome:
        if blocked:
            return EditOutcome(
                error="Finish or cancel the current gesture before editing.",
                stats=field_obj.stats,
            )
        state = field_obj.review_state
        host = next(
            (h for h in field_obj.hosts if int(h.id) == int(host_id)),
            None,
        )
        if host is None:
            host = next(
                (h for h in field_obj.border_hosts if int(h.id) == int(host_id)),
                None,
            )
        if state is not None and state.is_geometry_locked(("host", host_id), field_obj):
            return EditOutcome(
                error="Restore or unlock the nucleus before editing its contour.",
                stats=field_obj.stats,
            )
        if state is not None and host_id in state.discarded_hosts:
            return EditOutcome(
                error="Restore or unlock the nucleus before editing its contour.",
                stats=field_obj.stats,
            )
        if host is None:
            return EditOutcome(
                error=(
                    f"Committed contour ignored: nucleus #{host_id} "
                    "is not in current field"
                ),
                stats=field_obj.stats,
            )
        try:
            normalized = _normalize_contour(points)
        except (TypeError, ValueError, IndexError) as exc:
            return EditOutcome(
                error=f"Committed contour rejected: {exc}",
                stats=field_obj.stats,
            )
        if self._contour_is_unchanged(host, normalized):
            return EditOutcome(
                changed=False,
                message=(
                    f"Nucleus #{host.id} contour unchanged — no edit recorded"
                ),
                stats=field_obj.stats,
            )
        snapshot = self._snapshot(field_obj)
        created_lazy = field_obj.review_state is None
        try:
            self._apply_contour_geometry(field_obj, host, normalized)
        except Exception as exc:
            self._restore_snapshot(field_obj, snapshot)
            return EditOutcome(
                changed=False,
                error=f"Contour edit for nucleus #{host.id} failed: {exc}",
                created_state_removed=created_lazy,
                rolled_back=True,
                stats=field_obj.stats,
            )
        return self._record_edit(field_obj, snapshot)

    # ---------------------------------------------------------- review

    def mark_reviewed(self, field_obj: ReviewedField, reviewed: bool) -> bool:
        target = bool(reviewed)
        if bool(field_obj.reviewed) == target:
            return False
        field_obj.reviewed = target
        return True
