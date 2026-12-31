"""Legacy T. cruzi session payload adapter (``cruzi_counter`` formats v1-v3).

The v1-v3 JSON files used T. cruzi vocabulary and flat per-field objects
(``nuclei``/``parasites``/``label_map``/``review``). This adapter converts them
into generic core ``ImageAnalysisResult`` values plus generic
``ReviewState``/``ReviewedField`` wrappers. New sessions are only written as
v4 by ``biocounter.review.storage``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

from ...core.api import (
    ConfigValues,
    FieldStats,
    HostObject,
    ImageAnalysisResult,
    ImageSet,
    StageDiagnostics,
    TargetObject,
    unpack_label_map,
)
from ...review.api import ReviewedField, ReviewState, SessionData, ensure_result_host_labels


class TcruziLegacyAdapter:
    """Convert ``cruzi_counter`` v1-v3 session JSON into review ``SessionData``."""

    legacy_format = "cruzi_counter"
    supported_versions = (1, 2, 3)

    def convert(self, payload: Mapping[str, Any], profile: Any) -> SessionData:
        data = dict(payload)
        root_raw = data.get("root_dir", "")
        if not isinstance(root_raw, str):
            raise ValueError(
                f"Session 'root_dir' must be a string, got "
                f"{type(root_raw).__name__}."
            )
        config_raw = data.get("config", {})
        if not isinstance(config_raw, Mapping):
            raise ValueError(
                f"Session 'config' must be a JSON object, got "
                f"{type(config_raw).__name__}."
            )
        session_config = ConfigValues.from_partial(
            profile.config_schema, dict(config_raw)
        )
        raw_results = data.get("results", [])
        if not isinstance(raw_results, list):
            raise ValueError(
                f"Session 'results' must be a list, got "
                f"{type(raw_results).__name__}."
            )
        results: list[ReviewedField] = []
        for index, raw in enumerate(raw_results):
            try:
                results.append(self._convert_result(raw, profile, session_config))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Session result #{index}: {exc}") from exc
        return SessionData(
            root_dir=root_raw,
            config=session_config,
            results=results,
            errors=self._convert_errors(data.get("errors", [])),
            cancelled=bool(data.get("cancelled", False)),
        )

    @staticmethod
    def _convert_errors(raw: Any) -> list[tuple[str, str]]:
        if not isinstance(raw, list):
            raise ValueError(
                f"Session 'errors' must be a list, got {type(raw).__name__}."
            )
        errors: list[tuple[str, str]] = []
        for entry in raw:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                raise ValueError(
                    "Session 'errors' entries must be [sample_id, message] pairs."
                )
            errors.append((str(entry[0]), str(entry[1])))
        return errors

    def _convert_result(
        self, raw: Any, profile: Any, session_config: ConfigValues
    ) -> ReviewedField:
        if not isinstance(raw, Mapping):
            raise ValueError(
                "Image result payload must be a JSON object, got "
                f"{type(raw).__name__}."
            )
        d = dict(raw)
        required = (
            "sample_id",
            "condition",
            "field_label",
            "ch1_path",
            "ch2_path",
        )
        missing = [key for key in required if key not in d]
        if missing:
            raise ValueError(f"Missing required field(s) in image result: {missing}")

        sample_id = d["sample_id"]
        condition = d["condition"]
        field_label = d["field_label"]
        field_number = int(d.get("field_number", 0) or 0)
        timepoint = d.get("timepoint", "unknown")
        channels = {"ch1": Path(d["ch1_path"]), "ch2": Path(d["ch2_path"])}
        reference_paths: dict[str, Path] = {}
        if d.get("contar_path"):
            reference_paths["contar"] = Path(d["contar_path"])
        image_set = ImageSet(
            sample_id=sample_id,
            metadata={
                "condition": condition,
                "field_label": field_label,
                "field_number": field_number,
                "timepoint": timepoint,
            },
            channels=channels,
            reference_paths=reference_paths,
        )

        nuclei = [HostObject.from_dict(item) for item in d.get("nuclei", [])]
        border_nuclei = [
            HostObject.from_dict(item) for item in d.get("border_nuclei", [])
        ]
        parasites = [
            TargetObject.from_dict(profile.normalize_target_payload(item))
            for item in d.get("parasites", [])
        ]

        labels = None
        label_map = d.get("label_map")
        if label_map is not None:
            labels = unpack_label_map(label_map)
        image_height = int(d.get("image_height", 0) or 0)
        image_width = int(d.get("image_width", 0) or 0)
        if labels is not None:
            if image_height <= 0:
                image_height = int(labels.shape[0])
            if image_width <= 0:
                image_width = int(labels.shape[1])
        image_shape = (
            (image_height, image_width)
            if image_height > 0 and image_width > 0
            else None
        )

        applied_config = None
        if "applied_config" in d:
            applied_raw = d["applied_config"]
            if not isinstance(applied_raw, Mapping):
                raise ValueError(
                    "Image result 'applied_config' must be a JSON object, got "
                    f"{type(applied_raw).__name__}."
                )
            applied_config = ConfigValues.from_partial(
                profile.config_schema, dict(applied_raw)
            )
        effective_config = applied_config or session_config
        applied_config = copy.deepcopy(effective_config)

        r_mem_px = float(d.get("r_mem_px", 0.0) or 0.0)
        reference_info = dict(d.get("reference_info") or {})
        border_eval_state = str(d.get("border_eval_state", "") or "")
        membrane_unknown = bool(d.get("membrane_unknown", False))
        border_warning = d.get("border_warning")
        association_diag = StageDiagnostics(
            stage_id="association",
            metrics={
                "r_mem_px": r_mem_px,
                "reference_info": reference_info,
                "border_eval_state": border_eval_state,
                "membrane_unknown": membrane_unknown,
                "border_warning": border_warning,
            },
        )

        result = ImageAnalysisResult(
            image_set=image_set,
            hosts=nuclei,
            border_hosts=border_nuclei,
            targets=parasites,
            stats=FieldStats(),
            host_labels=labels,
            image_shape=image_shape,
            diagnostics={"association": association_diag},
            applied_config=applied_config,
        )

        raw_review = d.get("review")
        if raw_review is not None:
            review_state = ReviewState.from_dict(raw_review, profile)
        else:
            review_state = ReviewState.from_unreviewed(profile, parasites)
        reviewed = bool(d.get("reviewed", False))
        field = ReviewedField(result, review_state, reviewed=reviewed)
        if result.host_labels is None:
            ensure_result_host_labels(result, effective_config, review_state)
        if raw_review is not None:
            review_state.validate_against(field)
        review_state.update_stats(field, effective_config)
        return field


LEGACY_ADAPTER = TcruziLegacyAdapter()
