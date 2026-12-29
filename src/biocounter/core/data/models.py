"""JSON-serializable models for the generic Biocounter dataset layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

GT_QUALITY_VALUES: tuple[str, ...] = ("exact", "approximate", "excluded")
GTQuality = Literal["exact", "approximate", "excluded"]

IMAGE_ROLES: tuple[str, ...] = ("raw_channel", "raw_composite", "annotated_only")
EXCEPTION_CODES: tuple[str, ...] = ("shared_image", "annotated_only")

SCHEMA_VERSION = 2
LAYOUT_NAME = "standardized-v2"


def validate_gt_quality(value: Any) -> bool:
    return isinstance(value, str) and value in GT_QUALITY_VALUES


@dataclass(frozen=True)
class FileIntegrity:
    path: str
    size: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "size": int(self.size), "sha256": self.sha256}


@dataclass(frozen=True)
class ImageFileSpec:
    file: str
    role: str
    channel: str | None
    size: int
    sha256: str
    width: int | None = None
    height: int | None = None
    format: str | None = None
    mode: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "file": self.file,
            "role": self.role,
            "channel": self.channel,
            "size": int(self.size),
            "sha256": self.sha256,
        }
        for key in ("width", "height", "format", "mode"):
            value = getattr(self, key)
            if value is not None:
                payload[key] = value
        return payload


@dataclass(frozen=True)
class SolutionRecord:
    profile: str
    experiment: str
    group: str
    image_id: str
    sample_id: str
    metadata: Mapping[str, Any]
    counts: Mapping[str, int | None]
    gt_quality: GTQuality
    quality_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    images: tuple[ImageFileSpec, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)
    profile_data: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    layout: str = LAYOUT_NAME

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "layout": self.layout,
            "profile": self.profile,
            "experiment": self.experiment,
            "group": self.group,
            "image_id": self.image_id,
            "sample_id": self.sample_id,
            "metadata": dict(self.metadata),
            "counts": dict(self.counts),
            "gt_quality": self.gt_quality,
            "quality_reasons": list(self.quality_reasons),
            "warnings": list(self.warnings),
            "images": [image.to_dict() for image in self.images],
            "provenance": dict(self.provenance),
            "profile_data": dict(self.profile_data),
        }


@dataclass(frozen=True)
class StandardImage:
    file: str
    path: Path
    role: str | None = None
    channel: str | None = None
    size: int | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class StandardField:
    sample_id: str
    experiment: str
    group: str
    image_id: str
    image_dir: Path
    images: tuple[StandardImage, ...]
    metadata: Mapping[str, Any]
    solution: SolutionRecord | None = None


@dataclass(frozen=True)
class DatasetException:
    code: str
    target: str
    reason: str
    provenance: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "target": self.target,
            "reason": self.reason,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class SourceImage:
    source: Path
    destination: str
    role: str
    channel: str | None = None
    width: int | None = None
    height: int | None = None
    format: str | None = None
    mode: str | None = None


@dataclass(frozen=True)
class SolutionDraft:
    counts: Mapping[str, int | None]
    gt_quality: GTQuality
    quality_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    profile_data: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FieldDraft:
    experiment: str
    group: str
    image_id: str
    sample_id: str
    metadata: Mapping[str, Any]
    images: tuple[SourceImage, ...]
    solution: SolutionDraft | None = None


@dataclass(frozen=True)
class DatasetDraft:
    experiment: str
    groups: tuple[str, ...]
    fields: tuple[FieldDraft, ...]
    exceptions: tuple[DatasetException, ...] = ()
    sources: tuple[Mapping[str, Any], ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetManifest:
    schema_version: int
    layout: str
    profile: str
    experiments: Mapping[str, Any]
    totals: Mapping[str, int]
    inventory: tuple[FileIntegrity, ...]
    exceptions: tuple[DatasetException, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "layout": self.layout,
            "profile": self.profile,
            "experiments": dict(self.experiments),
            "totals": dict(self.totals),
            "inventory": [item.to_dict() for item in self.inventory],
            "exceptions": [item.to_dict() for item in self.exceptions],
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    path: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "severity": self.severity,
            "code": self.code,
            "path": self.path,
            "message": self.message,
        }
        if self.details:
            payload["details"] = dict(self.details)
        return payload


@dataclass(frozen=True)
class ValidationReport:
    ok: bool
    errors: tuple[ValidationIssue, ...] = ()
    warnings: tuple[ValidationIssue, ...] = ()
    inventory_summary: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "errors": [issue.to_dict() for issue in self.errors],
            "warnings": [issue.to_dict() for issue in self.warnings],
            "inventory_summary": dict(self.inventory_summary),
        }


@dataclass(frozen=True)
class ConversionSummary:
    command: str
    dataset_root: str
    written: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()
    dry_run: bool = False
    ok: bool = True
    warnings: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "command": self.command,
            "ok": bool(self.ok),
            "dataset_root": self.dataset_root,
            "written": list(self.written),
            "unchanged": list(self.unchanged),
            "dry_run": bool(self.dry_run),
            "warnings": list(self.warnings),
            "details": dict(self.details),
        }
