"""Small constructors for migrated core model fixtures in tests."""

from __future__ import annotations

from biocounter.core.models import Geometry, HostObject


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
