"""Generic domain models shared by core, review, UI and profiles."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional

import numpy as np

Point = tuple[float, float]
JSONValue = Any


@dataclass
class Geometry:
    """Spatial and photometric properties of a detected object."""

    x: float
    y: float
    area: int
    solidity: float
    equiv_radius: Optional[float] = None
    contour_xy: Optional[list[Point]] = None
    mean_intensity: Optional[float] = None
    peak_intensity: Optional[float] = None

    def __deepcopy__(self, memo: dict[int, Any]) -> "Geometry":
        # Every other field is a scalar and points are tuples: copying the list
        # is a full copy, at a fraction of the cost of the generic recursion.
        contour = None if self.contour_xy is None else list(self.contour_xy)
        return replace(self, contour_xy=contour)


def _copy_object(obj: Any, memo: dict[int, Any]) -> Any:
    """Deep copy of a host/target: only geometry and measurements are mutable."""
    clone = object.__new__(type(obj))
    clone.__dict__.update(obj.__dict__)
    clone.geometry = copy.deepcopy(obj.geometry, memo)
    clone.measurements = dict(obj.measurements)
    return clone


@dataclass
class HostObject:
    """A detected host (for example a cell nucleus)."""

    id: int
    geometry: Geometry
    class_id: Optional[str] = None
    touches_border: bool = False
    border_state: Optional[str] = None
    manual: bool = False
    uncertain: bool = False
    uncertainty_reason: Optional[str] = None
    confidence: Optional[float] = None
    measurements: dict[str, float] = field(default_factory=dict)

    __deepcopy__ = _copy_object

    # Compatibility accessors for phase-2 consumers that are decomposed later.
    @property
    def x(self) -> float:
        return self.geometry.x

    @x.setter
    def x(self, value: float) -> None:
        self.geometry.x = float(value)

    @property
    def y(self) -> float:
        return self.geometry.y

    @y.setter
    def y(self, value: float) -> None:
        self.geometry.y = float(value)

    @property
    def area(self) -> int:
        return self.geometry.area

    @area.setter
    def area(self, value: int) -> None:
        self.geometry.area = int(value)

    @property
    def solidity(self) -> float:
        return self.geometry.solidity

    @solidity.setter
    def solidity(self, value: float) -> None:
        self.geometry.solidity = float(value)

    @property
    def equiv_radius(self) -> float:
        if self.geometry.equiv_radius is not None:
            return float(self.geometry.equiv_radius)
        return float(np.sqrt(max(float(self.geometry.area), 1.0) / np.pi))

    @equiv_radius.setter
    def equiv_radius(self, value: float) -> None:
        self.geometry.equiv_radius = float(value)

    @property
    def contour_xy(self) -> Optional[list[Point]]:
        return self.geometry.contour_xy

    @contour_xy.setter
    def contour_xy(self, value: Optional[list[Point]]) -> None:
        self.geometry.contour_xy = value

    @property
    def mean_intensity(self) -> float:
        return 0.0 if self.geometry.mean_intensity is None else float(self.geometry.mean_intensity)

    @mean_intensity.setter
    def mean_intensity(self, value: float) -> None:
        self.geometry.mean_intensity = float(value)

    @property
    def peak_intensity(self) -> float:
        return 0.0 if self.geometry.peak_intensity is None else float(self.geometry.peak_intensity)

    @peak_intensity.setter
    def peak_intensity(self, value: float) -> None:
        self.geometry.peak_intensity = float(value)

    @property
    def border_uncertain_reason(self) -> Optional[str]:
        return self.uncertainty_reason

    @border_uncertain_reason.setter
    def border_uncertain_reason(self, value: Optional[str]) -> None:
        self.uncertainty_reason = value

    @property
    def membrane_unknown(self) -> bool:
        return bool(self.measurements.get("membrane_unknown", 0.0))

    @membrane_unknown.setter
    def membrane_unknown(self, value: bool) -> None:
        if value:
            self.measurements["membrane_unknown"] = 1.0
        else:
            self.measurements.pop("membrane_unknown", None)

    def move_to(self, x: float, y: float) -> None:
        """Move the host and keep its absolute-coordinate contour in sync."""
        new_x = float(x)
        new_y = float(y)
        dx = new_x - float(self.x)
        dy = new_y - float(self.y)
        self.geometry.x = new_x
        self.geometry.y = new_y
        if self.geometry.contour_xy is not None:
            self.geometry.contour_xy = [
                (float(px) + dx, float(py) + dy) for px, py in self.geometry.contour_xy
            ]

    def resize_radius(self, radius: float) -> None:
        """Set equivalent radius/area and scale any contour around the centroid."""
        new_radius = float(radius)
        old_radius = float(self.equiv_radius)
        if self.geometry.contour_xy is not None:
            if old_radius > 0.0:
                factor = new_radius / old_radius
                self.geometry.contour_xy = [
                    (
                        float(self.x) + (float(px) - float(self.x)) * factor,
                        float(self.y) + (float(py) - float(self.y)) * factor,
                    )
                    for px, py in self.geometry.contour_xy
                ]
            else:
                self.geometry.contour_xy = None
        self.geometry.equiv_radius = new_radius
        self.geometry.area = int(round(np.pi * new_radius * new_radius))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "x": float(self.x),
            "y": float(self.y),
            "area": int(self.area),
            "equiv_radius": float(self.equiv_radius),
            "solidity": float(self.solidity),
            "mean_intensity": float(self.mean_intensity),
            "touches_border": bool(self.touches_border),
            "manual": bool(self.manual),
        }
        if self.border_state is not None:
            payload["border_state"] = self.border_state
        if self.uncertainty_reason is not None:
            payload["border_uncertain_reason"] = self.uncertainty_reason
        if self.membrane_unknown:
            payload["membrane_unknown"] = True
        if self.contour_xy is not None:
            payload["contour_xy"] = [[float(x), float(y)] for x, y in self.contour_xy]
        return payload

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HostObject":
        contour_raw = d.get("contour_xy")
        contour = (
            [(float(pt[0]), float(pt[1])) for pt in contour_raw]
            if contour_raw
            else None
        )
        geom = Geometry(
            x=float(d["x"]),
            y=float(d["y"]),
            area=int(d.get("area", 1500)),
            solidity=float(d.get("solidity", 1.0)),
            equiv_radius=float(d.get("equiv_radius", 22.0)),
            contour_xy=contour,
            mean_intensity=float(d.get("mean_intensity", 50.0)),
        )
        host = cls(
            id=int(d["id"]),
            geometry=geom,
            touches_border=bool(d.get("touches_border", False)),
            border_state=d.get("border_state"),
            manual=bool(d.get("manual", False)),
            uncertainty_reason=d.get("border_uncertain_reason"),
        )
        if bool(d.get("membrane_unknown", False)):
            host.membrane_unknown = True
        return host


@dataclass
class TargetObject:
    """A detected target (for example a parasite body)."""

    id: int
    geometry: Geometry
    class_id: Optional[str] = None
    flagellated: bool = False
    host_id: Optional[int] = None
    distance_to_host: Optional[float] = None
    group_id: Optional[int] = None
    manual: bool = False
    uncertain: bool = False
    uncertainty_reason: Optional[str] = None
    confidence: Optional[float] = None
    measurements: dict[str, float] = field(default_factory=dict)
    count_state: Optional[str] = None

    __deepcopy__ = _copy_object

    # Compatibility accessors for phase-2 consumers that are decomposed later.
    @property
    def x(self) -> float:
        return self.geometry.x

    @x.setter
    def x(self, value: float) -> None:
        self.geometry.x = float(value)

    @property
    def y(self) -> float:
        return self.geometry.y

    @y.setter
    def y(self, value: float) -> None:
        self.geometry.y = float(value)

    @property
    def area(self) -> int:
        return self.geometry.area

    @area.setter
    def area(self, value: int) -> None:
        self.geometry.area = int(value)

    @property
    def core_area(self) -> int:
        return self.geometry.area

    @core_area.setter
    def core_area(self, value: int) -> None:
        self.geometry.area = int(value)

    @property
    def solidity(self) -> float:
        return self.geometry.solidity

    @solidity.setter
    def solidity(self, value: float) -> None:
        self.geometry.solidity = float(value)

    @property
    def equiv_radius(self) -> float:
        if self.geometry.equiv_radius is not None:
            return float(self.geometry.equiv_radius)
        return float(np.sqrt(max(float(self.geometry.area), 1.0) / np.pi))

    @equiv_radius.setter
    def equiv_radius(self, value: float) -> None:
        self.geometry.equiv_radius = float(value)

    @property
    def contour_xy(self) -> Optional[list[Point]]:
        return self.geometry.contour_xy

    @contour_xy.setter
    def contour_xy(self, value: Optional[list[Point]]) -> None:
        self.geometry.contour_xy = value

    @property
    def peak_intensity(self) -> float:
        return 0.0 if self.geometry.peak_intensity is None else float(self.geometry.peak_intensity)

    @peak_intensity.setter
    def peak_intensity(self, value: float) -> None:
        self.geometry.peak_intensity = float(value)

    @property
    def kind(self) -> Optional[str]:
        return self.class_id

    @kind.setter
    def kind(self, value: Optional[str]) -> None:
        self.class_id = value

    @property
    def assigned_cell_id(self) -> Optional[int]:
        return self.host_id

    @assigned_cell_id.setter
    def assigned_cell_id(self, value: Optional[int]) -> None:
        self.host_id = value

    @property
    def distance_to_nucleus(self) -> Optional[float]:
        return self.distance_to_host

    @distance_to_nucleus.setter
    def distance_to_nucleus(self, value: Optional[float]) -> None:
        self.distance_to_host = value

    @property
    def tail_length(self) -> float:
        return float(self.measurements.get("tail_length", 0.0))

    @tail_length.setter
    def tail_length(self, value: float) -> None:
        self.measurements["tail_length"] = float(value)

    @property
    def aspect_ratio(self) -> float:
        return float(self.measurements.get("aspect_ratio", 1.0))

    @aspect_ratio.setter
    def aspect_ratio(self, value: float) -> None:
        self.measurements["aspect_ratio"] = float(value)

    @property
    def in_cluster(self) -> bool:
        return bool(self.measurements.get("in_cluster", 0.0))

    @in_cluster.setter
    def in_cluster(self, value: bool) -> None:
        if value:
            self.measurements["in_cluster"] = 1.0
        else:
            self.measurements.pop("in_cluster", None)

    @property
    def border_uncertain_reason(self) -> Optional[str]:
        return self.uncertainty_reason

    @border_uncertain_reason.setter
    def border_uncertain_reason(self, value: Optional[str]) -> None:
        self.uncertainty_reason = value

    @property
    def membrane_unknown(self) -> bool:
        return bool(self.measurements.get("membrane_unknown", 0.0))

    @membrane_unknown.setter
    def membrane_unknown(self, value: bool) -> None:
        if value:
            self.measurements["membrane_unknown"] = 1.0
        else:
            self.measurements.pop("membrane_unknown", None)

    def move_to(self, x: float, y: float) -> None:
        new_x = float(x)
        new_y = float(y)
        dx = new_x - float(self.x)
        dy = new_y - float(self.y)
        self.geometry.x = new_x
        self.geometry.y = new_y
        if self.geometry.contour_xy is not None:
            self.geometry.contour_xy = [
                (float(px) + dx, float(py) + dy) for px, py in self.geometry.contour_xy
            ]

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "x": float(self.x),
            "y": float(self.y),
            "kind": self.class_id,
            "flagellated": bool(self.flagellated),
            "core_area": int(self.core_area),
            "peak_intensity": float(self.peak_intensity),
            "tail_length": float(self.tail_length),
            "aspect_ratio": float(self.aspect_ratio),
            "solidity": float(self.solidity),
            "in_cluster": bool(self.in_cluster),
            "assigned_cell_id": self.host_id,
            "distance_to_nucleus": (
                None if self.distance_to_host is None else float(self.distance_to_host)
            ),
            "uncertain": bool(self.uncertain),
            "manual": bool(self.manual),
        }
        if self.count_state is not None:
            payload["count_state"] = self.count_state
        if self.uncertainty_reason is not None:
            payload["border_uncertain_reason"] = self.uncertainty_reason
        if self.membrane_unknown:
            payload["membrane_unknown"] = True
        return payload

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TargetObject":
        kind = d["kind"]
        if kind is not None and not isinstance(kind, str):
            raise ValueError(f"Invalid target class {kind!r}; expected str or None")
        flagellated = d.get("flagellated", False)
        if not isinstance(flagellated, bool):
            raise ValueError(
                f"Invalid target flagellated {flagellated!r}; expected bool"
            )
        measurements: dict[str, float] = {
            "tail_length": float(d.get("tail_length", 8.0)),
            "aspect_ratio": float(d.get("aspect_ratio", 1.2)),
        }
        if bool(d.get("in_cluster", False)):
            measurements["in_cluster"] = 1.0
        geom = Geometry(
            x=float(d["x"]),
            y=float(d["y"]),
            area=int(d.get("core_area", 40)),
            solidity=float(d.get("solidity", 0.9)),
            peak_intensity=float(d.get("peak_intensity", 80.0)),
        )
        target = cls(
            id=int(d["id"]),
            geometry=geom,
            class_id=kind,
            flagellated=flagellated,
            host_id=d.get("assigned_cell_id"),
            distance_to_host=d.get("distance_to_nucleus"),
            manual=bool(d.get("manual", False)),
            uncertain=bool(d.get("uncertain", False)),
            uncertainty_reason=d.get("border_uncertain_reason"),
            measurements=measurements,
            count_state=d.get("count_state"),
        )
        if bool(d.get("membrane_unknown", False)):
            target.membrane_unknown = True
        return target


@dataclass
class FieldStats:
    """Profile-defined count values plus per-host target counts."""

    values: dict[str, int | float] = field(default_factory=dict)
    per_host_counts: dict[int, int] = field(default_factory=dict)

    def __getitem__(self, key: str) -> int | float:
        return self.values[key]

    def __getattr__(self, name: str) -> Any:
        values = self.__dict__.get("values")
        if values is not None and name in values:
            return values[name]
        raise AttributeError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "values": dict(self.values),
            "per_host_counts": {
                str(int(key)): int(value) for key, value in sorted(self.per_host_counts.items())
            },
        }


@dataclass
class StageDiagnostics:
    """Generic diagnostics emitted by a stage or strategy."""

    stage_id: str
    duration_ms: float = 0.0
    counts: dict[str, int] = field(default_factory=dict)
    metrics: dict[str, JSONValue] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def __getattr__(self, name: str) -> Any:
        if name == "ms":
            return self.duration_ms
        counts = self.__dict__.get("counts")
        if counts is not None and name in counts:
            return counts[name]
        metrics = self.__dict__.get("metrics")
        if metrics is not None and name in metrics:
            return metrics[name]
        raise AttributeError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "duration_ms": float(self.duration_ms),
            "counts": dict(self.counts),
            "metrics": dict(self.metrics),
            "warnings": list(self.warnings),
        }


@dataclass
class ImageSet:
    """A field of view described by generic metadata and channel paths."""

    sample_id: str
    metadata: dict[str, str | int]
    channels: dict[str, Any]
    reference_paths: dict[str, Any] = field(default_factory=dict)
    # Compatibility properties for legacy phase-2 consumers.
    @property
    def condition(self) -> str:
        return str(self.metadata.get("condition", ""))

    @property
    def field_label(self) -> str:
        return str(self.metadata.get("field_label", ""))

    @property
    def field_number(self) -> int:
        value = self.metadata.get("field_number", 0)
        return int(value) if isinstance(value, (int, float, str)) else 0

    @property
    def timepoint(self) -> str:
        return str(self.metadata.get("timepoint", ""))

    def metadata_for(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)


@dataclass
class LoadedField:
    """A field whose declared channels have been loaded into memory."""

    image_set: ImageSet
    channels: Mapping[str, np.ndarray]


@dataclass
class HostDetectionResult:
    hosts: list[HostObject]
    border_hosts: list[HostObject]
    labels: Optional[np.ndarray]
    diagnostics: StageDiagnostics


@dataclass
class TargetDetectionResult:
    targets: list[TargetObject]
    diagnostics: StageDiagnostics


@dataclass
class TargetClassificationResult:
    targets: list[TargetObject]
    diagnostics: StageDiagnostics
    excluded_target_ids: frozenset[int] = field(default_factory=frozenset)
    split_families: tuple[tuple[tuple[int, ...], ...], ...] = ()


@dataclass
class AssociationResult:
    hosts: list[HostObject]
    border_hosts: list[HostObject]
    targets: list[TargetObject]
    diagnostics: StageDiagnostics
    split_families: tuple[tuple[tuple[int, ...], ...], ...] = ()


@dataclass(frozen=True)
class Provenance:
    profile_id: str
    profile_version: int
    stage_strategy_ids: dict[str, str]
