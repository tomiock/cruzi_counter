"""Generic review contracts shared by review state, policies, and profiles."""

from __future__ import annotations

from typing import Any, Optional, Protocol, runtime_checkable

from ..core.api import ClassSpec, ConfigValues, HostObject, Profile, TargetObject

# Forward-declared placeholder for the schema-3 reviewed field; a concrete
# ReviewedField type arrives with the session/export phases.
ReviewedField = Any


@runtime_checkable
class ReviewPolicy(Protocol):
    """Profile-owned business rules used by generic review operations."""

    def prepare_merged_host(
        self,
        candidate: HostObject,
        labels: Any,
        field: ReviewedField,
        config: ConfigValues,
    ) -> Optional[HostObject]:
        ...

    def validate_drawn_host(
        self,
        host: HostObject,
        field: ReviewedField,
        config: ConfigValues,
    ) -> bool:
        ...

    def can_assign_host(
        self,
        host: HostObject,
        target: TargetObject,
        field: ReviewedField,
        config: ConfigValues,
    ) -> bool:
        ...

    def count_exclusion_reason(
        self,
        target: TargetObject,
        host: Optional[HostObject],
        field: ReviewedField,
        config: ConfigValues,
    ) -> Optional[str]:
        ...


@runtime_checkable
class ReviewProfile(Profile, Protocol):
    """Core profile extended with review policy and later-phase slots."""

    review_policy: ReviewPolicy
    excel_spec: Any
    ui: Any
    legacy_sessions: tuple[Any, ...]


def class_spec_for(profile: ReviewProfile, class_id: str) -> ClassSpec:
    """Return the declared class spec or raise a clear ValueError."""
    for spec in profile.classes:
        if spec.id == class_id:
            return spec
    raise ValueError(f"Unknown target class: {class_id}")
