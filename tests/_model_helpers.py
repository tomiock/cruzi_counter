"""Small constructors for migrated core model fixtures in tests."""

from __future__ import annotations

from biocounter.core.models import Geometry, HostObject, TargetObject


def make_host(
    id: int,
    x: float,
    y: float,
    area: int = 1500,
    equiv_radius: float | None = None,
    solidity: float = 1.0,
    mean_intensity: float = 50.0,
    *,
    touches_border: bool = False,
    manual: bool = False,
    border_state: str | None = None,
    border_uncertain_reason: str | None = None,
    membrane_unknown: bool = False,
    contour_xy: list[tuple[float, float]] | None = None,
    uncertainty_reason: str | None = None,
    class_id: str | None = None,
    uncertain: bool = False,
    confidence: float | None = None,
    measurements: dict[str, float] | None = None,
    **extra: object,
) -> HostObject:
    if extra:
        raise TypeError(f"Unexpected make_host keyword(s): {sorted(extra)}")
    geometry = Geometry(
        x=float(x),
        y=float(y),
        area=int(area),
        solidity=float(solidity),
        equiv_radius=(
            float(equiv_radius)
            if equiv_radius is not None
            else float((3.141592653589793 * max(int(area), 1)) ** 0.5 / 3.141592653589793)
        ),
        contour_xy=contour_xy,
        mean_intensity=float(mean_intensity),
    )
    host = HostObject(
        id=int(id),
        geometry=geometry,
        class_id=class_id,
        touches_border=bool(touches_border),
        border_state=border_state,
        manual=bool(manual),
        uncertain=bool(uncertain),
        uncertainty_reason=uncertainty_reason or border_uncertain_reason,
        confidence=confidence,
        measurements=dict(measurements or {}),
    )
    if membrane_unknown:
        host.membrane_unknown = True
    return host


def make_target(
    id: int,
    x: float,
    y: float,
    kind: str | None = None,
    core_area: int = 0,
    peak_intensity: float = 0.0,
    tail_length: float = 0.0,
    aspect_ratio: float = 1.0,
    solidity: float = 1.0,
    in_cluster: bool = False,
    assigned_cell_id: int | None = None,
    distance_to_nucleus: float | None = None,
    uncertain: bool = False,
    manual: bool = False,
    count_state: str | None = None,
    border_uncertain_reason: str | None = None,
    membrane_unknown: bool = False,
    *,
    geometry: Geometry | None = None,
    class_id: str | None = None,
    host_id: int | None = None,
    distance_to_host: float | None = None,
    group_id: int | None = None,
    confidence: float | None = None,
    uncertainty_reason: str | None = None,
    measurements: dict[str, float] | None = None,
    flagellated: bool = False,
    **extra: object,
) -> TargetObject:
    if extra:
        raise TypeError(f"Unexpected make_target keyword(s): {sorted(extra)}")
    if geometry is None:
        geometry = Geometry(
            x=float(x),
            y=float(y),
            area=int(core_area),
            solidity=float(solidity),
            equiv_radius=float((3.141592653589793 * max(int(core_area), 1)) ** 0.5 / 3.141592653589793),
            peak_intensity=float(peak_intensity),
        )
    values = {
        "tail_length": float(tail_length),
        "aspect_ratio": float(aspect_ratio),
        "in_cluster": float(bool(in_cluster)),
    }
    if measurements:
        values.update(measurements)
    raw_kind = class_id if class_id is not None else kind
    flag = bool(flagellated) or raw_kind == "trypomastigote"
    base_kind = (
        "amastigote"
        if raw_kind in {"trypomastigote", "extracellular"}
        else raw_kind
    )
    owner = host_id if host_id is not None else assigned_cell_id
    distance = distance_to_host if distance_to_host is not None else distance_to_nucleus
    if flag:
        owner = None
        distance = None
    target = TargetObject(
        id=int(id),
        geometry=geometry,
        class_id=base_kind,
        flagellated=flag,
        host_id=owner,
        distance_to_host=distance,
        group_id=group_id,
        manual=bool(manual),
        uncertain=bool(uncertain),
        uncertainty_reason=(
            uncertainty_reason if uncertainty_reason is not None else border_uncertain_reason
        ),
        confidence=confidence,
        measurements=values,
        count_state=count_state,
    )
    if membrane_unknown:
        target.membrane_unknown = True
    return target
