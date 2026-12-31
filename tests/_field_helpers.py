"""Honest builders for modern result fixtures and explicit legacy payloads.

``make_field`` constructs a real ``core.ImageAnalysisResult`` wrapped by a
``review.ReviewedField``.  ``legacy_field_payload``/``legacy_session_payload``
build explicit v1-v3 JSON fixtures for legacy adapter tests; production code
never serializes new results to those formats.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from biocounter.core.api import (
    ConfigValues,
    FieldStats,
    HostObject,
    ImageAnalysisResult,
    ImageSet,
    StageDiagnostics,
    TargetObject,
)
from biocounter.core.storage import pack_label_map
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review.api import ReviewedField, ReviewState


_UNSET = object()


def wrap_result(
    result: ImageAnalysisResult,
    *,
    review_state: Any = _UNSET,
    reviewed: bool = False,
) -> ReviewedField:
    if not isinstance(result, ImageAnalysisResult):
        raise TypeError(
            f"wrap_result expects ImageAnalysisResult, got {type(result).__name__}"
        )
    if review_state is _UNSET:
        review_state = ReviewState.from_unreviewed(TCRUZI_PROFILE, result.targets)
    return ReviewedField(result, review_state, reviewed=reviewed)


def make_image_set(
    sample_id: str,
    *,
    condition: str = "synthetic",
    field_label: str = "synthetic",
    field_number: int = 1,
    timepoint: str = "0hpi",
    ch1_path: Any = None,
    ch2_path: Any = None,
) -> ImageSet:
    channels = {
        "ch1": Path(ch1_path) if ch1_path is not None else None,
        "ch2": Path(ch2_path) if ch2_path is not None else None,
    }
    return ImageSet(
        sample_id=sample_id,
        metadata={
            "condition": condition,
            "field_label": field_label,
            "field_number": int(field_number),
            "timepoint": timepoint,
        },
        channels=channels,
    )


def make_field(
    *,
    sample_id: str,
    condition: str = "synthetic",
    field_label: str = "synthetic",
    field_number: int = 1,
    timepoint: str = "0hpi",
    ch1_path: Any = None,
    ch2_path: Any = None,
    image_set: ImageSet | None = None,
    hosts: Optional[list[HostObject]] = None,
    border_hosts: Optional[list[HostObject]] = None,
    targets: Optional[list[TargetObject]] = None,
    stats: Optional[FieldStats] = None,
    host_labels: Optional[np.ndarray] = None,
    image_shape: Optional[tuple[int, int]] = None,
    image_width: int = 0,
    image_height: int = 0,
    diagnostics: Optional[dict[str, StageDiagnostics]] = None,
    applied_config: Optional[ConfigValues] = None,
    provenance: Any = None,
    r_mem_px: float = 0.0,
    reference_info: Optional[dict[str, Any]] = None,
    border_eval_state: str = "",
    membrane_unknown: bool = False,
    border_warning: Any = None,
    review_state: Any = _UNSET,
    reviewed: bool = False,
) -> ReviewedField:
    """Build a real ReviewedField fixture with production defaults.

    When ``review_state`` is omitted, an unreviewed state is derived from the
    targets (mirroring ``pipeline.analyze_image_set``); pass an explicit
    ``ReviewState`` or ``None`` when a test needs that exact state.
    """
    if image_set is None:
        image_set = make_image_set(
            sample_id,
            condition=condition,
            field_label=field_label,
            field_number=field_number,
            timepoint=timepoint,
            ch1_path=ch1_path,
            ch2_path=ch2_path,
        )
    host_list = list(hosts or [])
    border_list = list(border_hosts or [])
    target_list = list(targets or [])
    if image_shape is None and image_height > 0 and image_width > 0:
        image_shape = (int(image_height), int(image_width))
    elif image_shape is None and host_labels is not None:
        image_shape = (int(host_labels.shape[0]), int(host_labels.shape[1]))
    if diagnostics is None:
        diagnostics = {
            "association": StageDiagnostics(
                stage_id="association",
                metrics={
                    "r_mem_px": float(r_mem_px or 0.0),
                    "reference_info": dict(reference_info or {}),
                    "border_eval_state": str(border_eval_state or ""),
                    "membrane_unknown": bool(membrane_unknown),
                    "border_warning": border_warning,
                },
            )
        }
    result = ImageAnalysisResult(
        image_set=image_set,
        hosts=host_list,
        border_hosts=border_list,
        targets=target_list,
        stats=stats if stats is not None else FieldStats(),
        host_labels=host_labels,
        image_shape=image_shape,
        diagnostics=diagnostics,
        applied_config=applied_config,
        provenance=provenance,
    )
    if review_state is _UNSET:
        review_state = ReviewState.from_unreviewed(TCRUZI_PROFILE, target_list)
    return ReviewedField(result, review_state, reviewed=reviewed)


def legacy_field_payload(
    field: ReviewedField,
    config: ConfigValues | None = None,
    *,
    include_review: bool = True,
) -> dict[str, Any]:
    """Build an explicit flat v1-v3 field fixture from a real field."""
    field.ensure_nuclei_labels(
        field.applied_config if field.applied_config is not None else config
    )
    payload: dict[str, Any] = {
        "sample_id": field.sample_id,
        "condition": field.condition,
        "field_label": field.field_label,
        "field_number": field.field_number,
        "timepoint": field.timepoint,
        "ch1_path": str(_channel_path(field.result.image_set, 0)),
        "ch2_path": str(_channel_path(field.result.image_set, 1)),
        "ch4_path": None,
        "nuclei": [n.to_dict() for n in field.hosts],
        "border_nuclei": [b.to_dict() for b in field.border_hosts],
        "parasites": [p.to_dict() for p in field.targets],
        "reviewed": bool(field.reviewed),
        "image_width": int(field.image_width),
        "image_height": int(field.image_height),
        "r_mem_px": float(field.r_mem_px),
        "reference_info": dict(field.reference_info),
        "border_eval_state": field.border_eval_state,
        "membrane_unknown": bool(field.membrane_unknown),
        "border_warning": field.border_warning,
    }
    if field.host_labels is not None:
        payload["label_map"] = pack_label_map(field.host_labels)
    if include_review and field.review_state is not None:
        payload["review"] = field.review_state.to_dict()
    if field.applied_config is not None and (
        config is None or field.applied_config != config
    ):
        payload["applied_config"] = field.applied_config.to_dict()
    return payload


def legacy_session_payload(
    results: list[dict[str, Any]],
    *,
    version: int = 2,
    config: ConfigValues | None = None,
    root_dir: str = "",
    errors: Optional[list[list[str]]] = None,
    cancelled: bool = False,
) -> dict[str, Any]:
    return {
        "version": int(version),
        "root_dir": root_dir,
        "config": config.to_dict() if config is not None else {},
        "results": results,
        "errors": list(errors or []),
        "cancelled": bool(cancelled),
    }


def _channel_path(image_set: ImageSet, index: int) -> Any:
    keys = ("ch1", "ch2")
    if index < len(keys) and keys[index] in image_set.channels:
        return image_set.channels[keys[index]]
    values = list(image_set.channels.values())
    return values[index] if index < len(values) else None
