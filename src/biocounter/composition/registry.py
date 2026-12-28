"""Static registry of built-in Biocounter profiles."""

from __future__ import annotations

from types import MappingProxyType

from ..core.contracts import Profile
from ..core.errors import ProfileContractError
from ..profiles.tcruzi.profile import TCRUZI_PROFILE

PROFILES: MappingProxyType = MappingProxyType({"tcruzi": TCRUZI_PROFILE})


def profile_ids() -> tuple[str, ...]:
    return tuple(PROFILES)


def get_profile(profile_id: str = "tcruzi") -> Profile:
    try:
        return PROFILES[profile_id]
    except KeyError as exc:
        available = ", ".join(profile_ids())
        raise ProfileContractError(
            f"Unknown profile {profile_id!r}; available profiles: {available}"
        ) from exc
