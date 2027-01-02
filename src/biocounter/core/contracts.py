"""Generic contracts and strategy protocols for Biocounter profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Optional, Protocol

from .models import (
    AssociationResult,
    FieldStats,
    HostDetectionResult,
    LoadedField,
    TargetClassificationResult,
    TargetDetectionResult,
)

if TYPE_CHECKING:
    from .config import ConfigSchema, ConfigValues


StageStrategyKind = Literal[
    "host_detector",
    "target_detector",
    "target_classifier",
    "associator",
]


ChannelRole = Literal["host", "target", "aux"]


@dataclass(frozen=True)
class ChannelSpec:
    id: str
    label: str
    order: int
    required: bool = True
    role: ChannelRole = "aux"
    aliases: tuple[str, ...] = ()
    fluorophore: str = ""
    color: Optional[tuple[int, int, int]] = None
    emission_nm: Optional[int] = None
    excitation_nm: Optional[int] = None


def format_channel_tooltip(label: str, spec: ChannelSpec) -> str:
    """Build a channel tooltip from label and generic spec metadata."""
    parts = [str(label), f"id: {spec.id}", f"role: {spec.role}"]
    fluorophore = str(spec.fluorophore or "").strip()
    if fluorophore:
        parts.append(f"fluorophore: {fluorophore}")
    color = spec.color
    if color is not None:
        try:
            r, g, b = (int(component) for component in color)
            parts.append(f"color: RGB({r}, {g}, {b})")
        except (TypeError, ValueError):
            pass
    return " · ".join(parts)


@dataclass(frozen=True)
class MetadataFieldSpec:
    key: str
    label: str
    kind: Literal["str", "int"]
    order: int = 0


@dataclass(frozen=True)
class ClassSpec:
    id: str
    label: str
    short_label: str
    assignable_to_host: bool = False
    allow_unassign: bool = False
    counted: bool = True
    # Host-assignable class adopted when this non-host class is manually
    # assigned to a nucleus (for example a free parasite becoming an
    # intracellular one).
    manual_assign_class: Optional[str] = None


@dataclass(frozen=True)
class CountSpec:
    id: str
    label: str
    kind: Literal["count", "ratio", "average"] = "count"
    decimals: int = 0
    number_format: str = "0"
    group: str = "field"
    summary: bool = True


@dataclass(frozen=True)
class DiagnosticSpec:
    id: str
    label: str
    stage_id: str
    format: str = "{}"


@dataclass(frozen=True)
class StageSpec:
    id: str
    label: str
    strategy_kind: StageStrategyKind
    depends_on: tuple[str, ...] = ()
    input_channels: tuple[str, ...] = ()
    order: int = 0
    # Read when present, but do not make the stage part of that channel's scope.
    context_channels: tuple[str, ...] = ()


class HostDetector(Protocol):
    strategy_id: str

    def detect(self, field: LoadedField, config: "ConfigValues") -> HostDetectionResult:
        ...


class TargetDetector(Protocol):
    strategy_id: str

    def detect(
        self,
        field: LoadedField,
        hosts: Optional[HostDetectionResult],
        config: "ConfigValues",
    ) -> TargetDetectionResult:
        ...


class TargetClassifier(Protocol):
    strategy_id: str

    def classify(
        self,
        field: LoadedField,
        hosts: Optional[HostDetectionResult],
        targets: TargetDetectionResult,
        config: "ConfigValues",
    ) -> TargetClassificationResult:
        ...


class HostTargetAssociator(Protocol):
    strategy_id: str

    def associate(
        self,
        field: LoadedField,
        hosts: HostDetectionResult,
        targets: TargetClassificationResult,
        config: "ConfigValues",
    ) -> AssociationResult:
        ...


class CountPolicy(Protocol):
    strategy_id: str

    def compute(self, result: AssociationResult, config: "ConfigValues") -> FieldStats:
        ...


@dataclass(frozen=True)
class Strategies:
    host_detector: HostDetector
    target_detector: TargetDetector
    target_classifier: TargetClassifier
    associator: HostTargetAssociator
    count_policy: CountPolicy


@dataclass(frozen=True)
class EvaluationCountSpec:
    """Mapping from a profile count to its evaluation/report key."""

    count_id: str
    report_key: str
    label: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluationGroupSpec:
    """Dimension used to aggregate evaluation results."""

    key: str
    label: str
    order: tuple[str, ...] = ()
    resolver: Optional[Callable[[Mapping[str, Any]], str]] = None


@dataclass(frozen=True)
class EvaluationSpec:
    """Generic evaluation declaration attached to a profile."""

    counts: tuple[EvaluationCountSpec, ...] = ()
    groups: tuple[EvaluationGroupSpec, ...] = ()
    legacy_gt_keys: Mapping[str, str] = field(default_factory=dict)


class Profile(Protocol):
    profile_id: str
    profile_version: int
    config_schema: "ConfigSchema"
    metadata_fields: tuple[MetadataFieldSpec, ...]
    channels: tuple[ChannelSpec, ...]
    classes: tuple[ClassSpec, ...]
    counts: tuple[CountSpec, ...]
    diagnostics: tuple[DiagnosticSpec, ...]
    stages: tuple[StageSpec, ...]
    strategies: Strategies
    evaluation: EvaluationSpec
