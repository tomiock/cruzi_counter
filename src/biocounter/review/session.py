"""Review session wrapper types and result helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from ..core.api import (
    ChannelSpec,
    ConfigValues,
    FieldStats,
    HostObject,
    ImageAnalysisResult,
    ImageSet,
    StageDiagnostics,
    TargetObject,
    rasterize_nuclei_labels,
    field_view_key,
)

if TYPE_CHECKING:  # pragma: no cover
    from .state import ReviewState


def association_metrics(result: Any) -> dict[str, Any]:
    """Return the association stage metrics for a pure or legacy result."""
    diagnostics = getattr(result, "diagnostics", None)
    if isinstance(diagnostics, dict):
        stage = diagnostics.get("association")
        if isinstance(stage, StageDiagnostics):
            return stage.metrics
    return {}


def association_value(result: Any, key: str, default: Any = None) -> Any:
    if isinstance(getattr(result, "diagnostics", None), dict):
        metrics = association_metrics(result)
        if key in metrics:
            return metrics[key]
    return getattr(result, key, default)


def set_association_metrics(result: Any, **updates: Any) -> None:
    """Write association diagnostics into a pure result (legacy fallback)."""
    diagnostics = getattr(result, "diagnostics", None)
    if isinstance(diagnostics, dict):
        stage = diagnostics.get("association")
        if not isinstance(stage, StageDiagnostics):
            stage = StageDiagnostics(stage_id="association")
            diagnostics["association"] = stage
        stage.metrics.update(updates)
        return
    for key, value in updates.items():
        setattr(result, key, value)


def apply_association_diagnostics(result: Any, diagnostics: StageDiagnostics) -> None:
    """Store freshly computed association diagnostics on a pure result."""
    result_diag = getattr(result, "diagnostics", None)
    if isinstance(result_diag, dict):
        result_diag["association"] = diagnostics
        return
    for key in (
        "r_mem_px",
        "reference_info",
        "border_eval_state",
        "membrane_unknown",
        "border_warning",
    ):
        if hasattr(diagnostics, key):
            setattr(result, key, getattr(diagnostics, key))


def _item_signature(item: HostObject) -> tuple[Any, ...]:
    contour = None
    if item.contour_xy is not None:
        contour = tuple(
            (round(float(px), 3), round(float(py), 3))
            for px, py in item.contour_xy
        )
    return (
        int(item.id),
        round(float(item.x), 4),
        round(float(item.y), 4),
        int(item.area),
        round(float(item.equiv_radius), 4),
        round(float(item.solidity), 4),
        contour,
    )


def _geometry_signature(result: Any) -> tuple[Any, ...]:
    hosts = list(getattr(result, "hosts", None) or getattr(result, "nuclei", []) or [])
    border = list(
        getattr(result, "border_hosts", None)
        or getattr(result, "border_nuclei", [])
        or []
    )
    return (
        tuple(_item_signature(item) for item in hosts),
        tuple(_item_signature(item) for item in border),
    )


def result_image_shape(result: Any) -> Optional[tuple[int, int]]:
    """Return the field (height, width), supporting pure and legacy results."""
    shape = getattr(result, "image_shape", None)
    if shape is not None:
        try:
            height, width = int(shape[0]), int(shape[1])
        except (TypeError, ValueError, IndexError):
            height, width = 0, 0
        if height > 0 and width > 0:
            return (height, width)
    height = int(getattr(result, "image_height", 0) or 0)
    width = int(getattr(result, "image_width", 0) or 0)
    if height > 0 and width > 0:
        return (height, width)
    labels = getattr(result, "host_labels", None)
    if labels is None:
        labels = getattr(result, "nuclei_labels", None)
    if labels is not None:
        return (int(labels.shape[0]), int(labels.shape[1]))
    return None


def ensure_result_host_labels(
    result: Any,
    config: ConfigValues | None = None,
    review_state: Optional["ReviewState"] = None,
) -> Optional[np.ndarray]:
    """Ensure geometry-conforming host labels on a pure or legacy result."""
    method = getattr(result, "ensure_host_labels", None)
    if callable(method) and not isinstance(result, ImageAnalysisResult):
        return method(config)
    labels = getattr(result, "host_labels", None)
    key = getattr(result, "_labels_geometry_key", None)
    if labels is not None and key == _geometry_signature(result):
        return labels
    shape = result_image_shape(result)
    result.host_labels = None
    try:
        result._labels_geometry_key = None
    except AttributeError:
        pass
    if shape is None:
        return None
    hosts = list(result.hosts)
    border_hosts = list(result.border_hosts)
    if review_state is not None and review_state.discarded_host_runs:
        archived = review_state.discarded_host_runs
        hosts = [host for host in hosts if host.id not in archived]
        border_hosts = [host for host in border_hosts if host.id not in archived]
    cfg = config if config is not None else result.applied_config
    labels = rasterize_nuclei_labels(hosts, border_hosts, shape, cfg)
    result.host_labels = labels
    try:
        result._labels_geometry_key = _geometry_signature(result)
    except AttributeError:
        pass
    return labels


def invalidate_result_host_labels(result: Any) -> None:
    if hasattr(result, "invalidate_nuclei_labels") and not isinstance(
        result, ImageAnalysisResult
    ):
        result.invalidate_nuclei_labels()
        return
    result.host_labels = None
    try:
        result._labels_geometry_key = None
    except AttributeError:
        pass


class ReviewedField:
    """A pure core result paired with its review state and review flags.

    The canonical attributes are ``result``, ``review_state``, ``reviewed`` and
    ``excluded``. Compatibility accessors forward legacy flat-field names to
    ``result`` so the phase-3 editor/GUI continue to work until phase 5.
    """

    def __init__(
        self,
        result: ImageAnalysisResult,
        review_state: Optional["ReviewState"],
        reviewed: bool = False,
        excluded: bool = False,
    ) -> None:
        if not isinstance(result, ImageAnalysisResult):
            raise TypeError(
                "ReviewedField.result must be an ImageAnalysisResult, got "
                f"{type(result).__name__}"
            )
        self.result = result
        self.review_state = review_state
        self.reviewed = bool(reviewed)
        self.excluded = bool(excluded)
        self._labels_geometry_key = None
        if result.host_labels is not None:
            self._labels_geometry_key = _geometry_signature(result)

    # ---- canonical result accessors -------------------------------------
    @property
    def hosts(self) -> list[HostObject]:
        return self.result.hosts

    @hosts.setter
    def hosts(self, value: list[HostObject]) -> None:
        self.result.hosts = value
        self.invalidate_nuclei_labels()

    @property
    def border_hosts(self) -> list[HostObject]:
        return self.result.border_hosts

    @border_hosts.setter
    def border_hosts(self, value: list[HostObject]) -> None:
        self.result.border_hosts = value
        self.invalidate_nuclei_labels()

    @property
    def targets(self) -> list[TargetObject]:
        return self.result.targets

    @targets.setter
    def targets(self, value: list[TargetObject]) -> None:
        self.result.targets = value

    @property
    def host_labels(self) -> Optional[np.ndarray]:
        return self.result.host_labels

    @host_labels.setter
    def host_labels(self, value: Optional[np.ndarray]) -> None:
        self.result.host_labels = value
        self._labels_geometry_key = (
            None if value is None else _geometry_signature(self.result)
        )

    @property
    def stats(self) -> FieldStats:
        return self.result.stats

    @stats.setter
    def stats(self, value: FieldStats) -> None:
        self.result.stats = value

    @property
    def image_shape(self) -> Optional[tuple[int, int]]:
        return self.result.image_shape

    @image_shape.setter
    def image_shape(self, value: Optional[tuple[int, int]]) -> None:
        self.result.image_shape = value

    @property
    def diagnostics(self) -> dict[str, StageDiagnostics]:
        return self.result.diagnostics

    @property
    def applied_config(self) -> Optional[ConfigValues]:
        return self.result.applied_config

    @applied_config.setter
    def applied_config(self, value: Optional[ConfigValues]) -> None:
        self.result.applied_config = value

    @property
    def image_set(self) -> ImageSet:
        return self.result.image_set

    @property
    def provenance(self):
        return self.result.provenance

    # ---- legacy flat-field compatibility --------------------------------
    @property
    def nuclei(self) -> list[HostObject]:
        return self.result.hosts

    @nuclei.setter
    def nuclei(self, value: list[HostObject]) -> None:
        self.result.hosts = value
        self.invalidate_nuclei_labels()

    @property
    def border_nuclei(self) -> list[HostObject]:
        return self.result.border_hosts

    @border_nuclei.setter
    def border_nuclei(self, value: list[HostObject]) -> None:
        self.result.border_hosts = value
        self.invalidate_nuclei_labels()

    @property
    def parasites(self) -> list[TargetObject]:
        return self.result.targets

    @parasites.setter
    def parasites(self, value: list[TargetObject]) -> None:
        self.result.targets = value

    @property
    def nuclei_labels(self) -> Optional[np.ndarray]:
        return self.result.host_labels

    @nuclei_labels.setter
    def nuclei_labels(self, value: Optional[np.ndarray]) -> None:
        self.host_labels = value

    def _image_shape(self) -> Optional[tuple[int, int]]:
        return result_image_shape(self.result)

    @property
    def image_width(self) -> int:
        shape = self.result.image_shape
        return int(shape[1]) if shape is not None else 0

    @image_width.setter
    def image_width(self, value: int) -> None:
        height = self.image_height
        self.result.image_shape = (height, int(value)) if height > 0 else None

    @property
    def image_height(self) -> int:
        shape = self.result.image_shape
        return int(shape[0]) if shape is not None else 0

    @image_height.setter
    def image_height(self, value: int) -> None:
        width = self.image_width
        self.result.image_shape = (int(value), width) if width > 0 else None

    @property
    def sample_id(self) -> str:
        return self.result.image_set.sample_id

    @property
    def condition(self) -> str:
        return self.result.image_set.condition

    @property
    def field_label(self) -> str:
        return self.result.image_set.field_label

    @property
    def field_number(self) -> int:
        return self.result.image_set.field_number

    @property
    def timepoint(self) -> str:
        return self.result.image_set.timepoint

    @property
    def r_mem_px(self) -> float:
        return float(association_value(self.result, "r_mem_px", 0.0) or 0.0)

    @r_mem_px.setter
    def r_mem_px(self, value: float) -> None:
        set_association_metrics(self.result, r_mem_px=float(value))

    @property
    def reference_info(self) -> dict[str, Any]:
        raw = association_value(self.result, "reference_info", {}) or {}
        return dict(raw)

    @reference_info.setter
    def reference_info(self, value: dict[str, Any]) -> None:
        set_association_metrics(self.result, reference_info=dict(value))

    @property
    def border_eval_state(self) -> str:
        return str(association_value(self.result, "border_eval_state", "") or "")

    @border_eval_state.setter
    def border_eval_state(self, value: str) -> None:
        set_association_metrics(self.result, border_eval_state=str(value))

    @property
    def membrane_unknown(self) -> bool:
        return bool(association_value(self.result, "membrane_unknown", False))

    @membrane_unknown.setter
    def membrane_unknown(self, value: bool) -> None:
        set_association_metrics(self.result, membrane_unknown=bool(value))

    @property
    def border_warning(self):
        return association_value(self.result, "border_warning", None)

    @border_warning.setter
    def border_warning(self, value: Any) -> None:
        set_association_metrics(self.result, border_warning=value)

    # ---- labels and recomputation ---------------------------------------
    def labels_conform_to_geometry(self) -> bool:
        if self.result.host_labels is None:
            return True
        return self._labels_geometry_key == _geometry_signature(self.result)

    def invalidate_nuclei_labels(self) -> None:
        self.result.host_labels = None
        self._labels_geometry_key = None

    def ensure_host_labels(
        self, config: ConfigValues | None = None
    ) -> Optional[np.ndarray]:
        return self.ensure_nuclei_labels(config)

    def ensure_nuclei_labels(
        self, config: ConfigValues | None = None
    ) -> Optional[np.ndarray]:
        if (
            self.result.host_labels is not None
            and self.labels_conform_to_geometry()
        ):
            return self.result.host_labels
        shape = result_image_shape(self.result)
        self.invalidate_nuclei_labels()
        if shape is None:
            return None
        hosts = self.result.hosts
        border_hosts = self.result.border_hosts
        if self.review_state is not None and self.review_state.discarded_host_runs:
            archived = self.review_state.discarded_host_runs
            hosts = [item for item in hosts if item.id not in archived]
            border_hosts = [item for item in border_hosts if item.id not in archived]
        cfg = config if config is not None else self.result.applied_config
        labels = rasterize_nuclei_labels(
            hosts, border_hosts, shape, cfg
        )
        self.result.host_labels = labels
        self._labels_geometry_key = _geometry_signature(self.result)
        return labels

    def recompute_association(self, config: ConfigValues) -> FieldStats:
        if self.review_state is None:
            raise ValueError("ReviewedField has no review_state for recomputation")
        self.ensure_nuclei_labels(config)
        return self.review_state.recalculate(self, config)

    def recompute_stats_only(
        self, config: ConfigValues | None = None
    ) -> FieldStats:
        self.ensure_nuclei_labels(config)
        if self.review_state is None:
            raise ValueError("ReviewedField has no review_state for recomputation")
        return self.review_state.update_stats(self, config)




@dataclass
class SessionData:
    """A persisted review session bound to one profile/config version."""

    root_dir: str
    config: ConfigValues
    results: list[ReviewedField] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)
    cancelled: bool = False
    display_settings: dict[str, dict[str, float]] = field(default_factory=dict)
    field_views: dict[str, dict[str, float]] = field(default_factory=dict)
    channels: tuple[ChannelSpec, ...] = ()

    @property
    def channel_manifest(self) -> tuple[ChannelSpec, ...]:
        """Return the resolved channel manifest persisted with the session."""
        return self.channels
