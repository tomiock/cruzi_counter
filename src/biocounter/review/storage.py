"""Session persistence for review state, always written as profile-aware v6.

Version 6 stores one pure core ``ImageAnalysisResult`` plus its generic
``ReviewState``, ``reviewed`` flag, and ``excluded`` flag per field, together
with the profile identifier/version. Versions 4 and 5 remain readable
(``excluded=False`` for v4); legacy target class ids are normalized on load.
Older v1-v3 profile-specific session files are delegated to the
profile-declared legacy session adapters (``profile.legacy_sessions``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from ..core.api import (
    ConfigValues,
    ImageAnalysisResult,
    result_from_dict,
    result_to_dict,
)
from .session import ReviewedField, SessionData
from .state import ReviewState

SESSION_VERSION = 6
SUPPORTED_SESSION_VERSIONS = (1, 2, 3, 4, 5, SESSION_VERSION)

_DISPLAY_SETTINGS_BOUNDS: dict[str, tuple[float, float, float]] = {
    "gain": (0.5, 3.5, 1.0),
    "black_point": (0.0, 64.0, 0.0),
    "gamma": (0.5, 2.0, 1.0),
    "sharpen": (0.0, 1.0, 0.0),
    "illumination": (0.0, 1.0, 0.0),
}


def _normalize_display_settings(raw: Any) -> dict[str, dict[str, float]]:
    """Sanitize and defensively deep-copy per-channel display settings."""
    if not isinstance(raw, Mapping):
        return {}
    cleaned: dict[str, dict[str, float]] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key:
            continue
        if not isinstance(value, Mapping):
            continue
        entry: dict[str, float] = {}
        for param, (low, high, default) in _DISPLAY_SETTINGS_BOUNDS.items():
            raw_val = value.get(param, default)
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                entry[param] = default
                continue
            fval = float(raw_val)
            if not math.isfinite(fval):
                entry[param] = default
                continue
            entry[param] = max(low, min(high, fval))
        cleaned[key] = entry
    return cleaned


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(
            f"{label} must be a JSON object, got {type(value).__name__}"
        )
    return dict(value)


def _profile_id(profile: Any) -> str:
    profile_id = getattr(profile, "profile_id", None)
    if not isinstance(profile_id, str) or not profile_id:
        raise ValueError("profile must expose a non-empty profile_id")
    return profile_id


def _profile_version(profile: Any) -> int:
    version = getattr(profile, "profile_version", None)
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("profile must expose a positive integer profile_version")
    return version


def _validate_config(profile: Any, config: Any) -> ConfigValues:
    schema = getattr(profile, "config_schema", None)
    if schema is None:
        raise ValueError("profile must expose config_schema")
    if not isinstance(config, ConfigValues):
        raise ValueError(
            f"Session 'config' must be a ConfigValues instance, got "
            f"{type(config).__name__}"
        )
    return ConfigValues.from_dict(schema, config.to_dict())


def _legacy_adapters(profile: Any) -> tuple[Any, ...]:
    adapters = getattr(profile, "legacy_sessions", ()) or ()
    if not isinstance(adapters, (list, tuple)):
        adapters = tuple(adapters)
    return tuple(adapters)


def _supported_versions(profile: Any) -> list[int]:
    versions = {4, 5, SESSION_VERSION}
    for adapter in _legacy_adapters(profile):
        adapter_versions = getattr(
            adapter, "supported_versions", getattr(adapter, "versions", ())
        )
        versions.update(int(v) for v in adapter_versions)
    return sorted(versions)


def session_to_dict(session: SessionData, profile: Any) -> dict[str, Any]:
    """Serialize a review session to the v5 JSON payload."""
    if not isinstance(session, SessionData):
        raise ValueError(
            f"session must be a SessionData instance, got {type(session).__name__}"
        )
    config = _validate_config(profile, session.config)
    results: list[dict[str, Any]] = []
    for index, field in enumerate(session.results):
        if not isinstance(field, ReviewedField):
            raise ValueError(
                f"Session result #{index} must be a ReviewedField, got "
                f"{type(field).__name__}"
            )
        result = field.result
        if not isinstance(result, ImageAnalysisResult):
            raise ValueError(
                f"Session result #{index} must wrap an ImageAnalysisResult"
            )
        if result.applied_config is not None:
            _validate_config(profile, result.applied_config)
        state = field.review_state
        if not isinstance(state, ReviewState):
            raise ValueError(
                f"Session result #{index} review_state must be a ReviewState"
            )
        effective_config = result.applied_config or config
        field.ensure_host_labels(effective_config)
        results.append(
            {
                "result": result_to_dict(result),
                "review_state": state.to_dict(),
                "reviewed": bool(field.reviewed),
                "excluded": bool(field.excluded),
            }
        )
    payload: dict[str, Any] = {
        "version": SESSION_VERSION,
        "profile_id": _profile_id(profile),
        "profile_version": _profile_version(profile),
        "root_dir": str(session.root_dir),
        "config": config.to_dict(),
        "results": results,
        "errors": [[str(sample_id), str(message)] for sample_id, message in session.errors],
        "cancelled": bool(session.cancelled),
    }
    normalized_display = _normalize_display_settings(session.display_settings)
    if normalized_display:
        payload["display_settings"] = normalized_display
    return payload


def _parse_session_payload(
    payload: dict[str, Any], profile: Any, *, allow_excluded: bool
) -> SessionData:
    profile_id = payload.get("profile_id")
    if not isinstance(profile_id, str) or not profile_id:
        raise ValueError("Session 'profile_id' must be a non-empty string")
    expected_id = _profile_id(profile)
    if profile_id != expected_id:
        raise ValueError(
            f"Session profile_id {profile_id!r} does not match profile "
            f"{expected_id!r}"
        )
    profile_version = payload.get("profile_version")
    if (
        isinstance(profile_version, bool)
        or not isinstance(profile_version, int)
        or profile_version < 1
    ):
        raise ValueError("Session 'profile_version' must be a positive integer")
    root_raw = payload.get("root_dir", "")
    if not isinstance(root_raw, str):
        raise ValueError(
            f"Session 'root_dir' must be a string, got {type(root_raw).__name__}"
        )
    config_raw = payload.get("config", {})
    if not isinstance(config_raw, Mapping):
        raise ValueError(
            f"Session 'config' must be a JSON object, got "
            f"{type(config_raw).__name__}"
        )
    schema = getattr(profile, "config_schema", None)
    if schema is None:
        raise ValueError("profile must expose config_schema")
    config = ConfigValues.from_partial(schema, dict(config_raw))
    results_raw = payload.get("results", [])
    if not isinstance(results_raw, list):
        raise ValueError(
            f"Session 'results' must be a list, got {type(results_raw).__name__}"
        )
    results: list[ReviewedField] = []
    for index, raw_entry in enumerate(results_raw):
        label = f"Session result #{index}"
        if not isinstance(raw_entry, Mapping):
            raise ValueError(
                f"{label} must be a JSON object, got {type(raw_entry).__name__}"
            )
        entry = dict(raw_entry)
        if "result" not in entry:
            raise ValueError(f"{label} is missing required field 'result'")
        if "review_state" not in entry:
            raise ValueError(f"{label} is missing required field 'review_state'")
        reviewed = entry.get("reviewed", False)
        if not isinstance(reviewed, bool):
            raise ValueError(f"{label} 'reviewed' must be a boolean")
        excluded = False
        if allow_excluded:
            excluded = entry.get("excluded", False)
            if not isinstance(excluded, bool):
                raise ValueError(f"{label} 'excluded' must be a boolean")
        try:
            result_payload = entry["result"]
            payload_normalizer = getattr(profile, "normalize_result_payload", None)
            if callable(payload_normalizer) and isinstance(result_payload, Mapping):
                result_payload = payload_normalizer(result_payload)
            normalizer = getattr(profile, "normalize_target_payload", None)
            if callable(normalizer) and isinstance(result_payload, Mapping):
                result_payload = dict(result_payload)
                target_key: Optional[str] = None
                if isinstance(result_payload.get("targets"), list):
                    target_key = "targets"
                elif "targets" not in result_payload and isinstance(
                    result_payload.get("parasites"), list
                ):
                    target_key = "parasites"
                if target_key is not None:
                    result_payload[target_key] = [
                        normalizer(target)
                        for target in result_payload[target_key]
                    ]
            result = result_from_dict(
                result_payload, profile, fallback_config=config
            )
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        try:
            state = ReviewState.from_dict(entry["review_state"], profile)
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        field = ReviewedField(result, state, reviewed=reviewed, excluded=excluded)
        try:
            state.validate_against(field)
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        state.update_stats(field, result.applied_config or config)
        results.append(field)
    display_settings = (
        _normalize_display_settings(payload.get("display_settings"))
        if allow_excluded
        else {}
    )
    return SessionData(
        root_dir=root_raw,
        config=config,
        results=results,
        errors=_parse_errors(payload.get("errors", [])),
        cancelled=bool(payload.get("cancelled", False)),
        display_settings=display_settings,
    )


def _session_v4_from_dict(payload: dict[str, Any], profile: Any) -> SessionData:
    return _parse_session_payload(payload, profile, allow_excluded=False)


def _session_v5_from_dict(payload: dict[str, Any], profile: Any) -> SessionData:
    return _parse_session_payload(payload, profile, allow_excluded=True)


def _parse_errors(raw: Any) -> list[tuple[str, str]]:
    if not isinstance(raw, list):
        raise ValueError(
            f"Session 'errors' must be a list, got {type(raw).__name__}"
        )
    errors: list[tuple[str, str]] = []
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            raise ValueError("Session 'errors' entries must be [sample_id, message] pairs")
        errors.append((str(entry[0]), str(entry[1])))
    return errors


def session_from_dict(payload: Any, profile: Any) -> SessionData:
    """Parse a persisted payload (v6, v5, v4, or legacy via profile adapters)."""
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Session file must contain a JSON object, got {type(payload).__name__}"
        )
    payload = dict(payload)
    supported = _supported_versions(profile)
    if "version" not in payload:
        raise ValueError(
            "Session file is missing required 'version' field; "
            f"supported versions: {supported}"
        )
    version = payload["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version not in supported:
        raise ValueError(
            f"Unsupported session version {version!r}; "
            f"supported versions: {supported}"
        )
    if version in (5, SESSION_VERSION):
        return _session_v5_from_dict(payload, profile)
    if version == 4:
        return _session_v4_from_dict(payload, profile)
    for adapter in _legacy_adapters(profile):
        adapter_versions = getattr(
            adapter, "supported_versions", getattr(adapter, "versions", ())
        )
        if version in adapter_versions:
            session = adapter.convert(payload, profile)
            if not isinstance(session, SessionData):
                raise ValueError(
                    "Legacy session adapter must return a SessionData instance"
                )
            return session
    raise ValueError(
        f"Unsupported session version {version!r}; "
        f"supported versions: {supported}"
    )


def load_session(path: str | Path, profile: Any) -> SessionData:
    """Load a review session from JSON, upgrading legacy formats if needed."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return session_from_dict(payload, profile)


def save_session(
    session: SessionData, path: str | Path, profile: Any
) -> None:
    """Atomically write a review session in v5 format."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = session_to_dict(session, profile)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)
