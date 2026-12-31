"""T. cruzi review policy implementing generic review decision rules."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ...core.api import (
    ConfigValues,
    HostObject,
    TargetObject,
    effective_border_state,
)
from .association import BORDER_UNCERTAIN_REASON, compute_stats
from .config import DEFAULT_CONFIG
from .io import CHANNELS, channel_display_label, extract_dominant_channel

_HOST_CHANNEL = next(spec for spec in CHANNELS if spec.role == "host")
_HOST_CHANNEL_LABEL = channel_display_label(_HOST_CHANNEL)

_LEGACY_COMMANDS = {
    "draw_nucleus": "draw_host",
    "add_nucleus": "draw_host",
    "add_parasite": "add_target",
    "move_parasite": "move_target",
    "assign": "assign_host",
    "unassign": "unassign_host",
    "reclassify": "reclassify_target",
    "discard": "discard",
    "restore": "restore",
    "delete": "delete",
    "lock": "lock",
    "unlock": "unlock",
    "lock_geometry": "lock_geometry",
    "exclude": "exclude",
    "draw_territory": "draw_territory",
    "delete_territory": "delete_territory",
    "move_parasite": "move_target",
    "del_parasite": "delete",
    "del_nucleus": "delete",
    "recalc": "recalculate",
}


@dataclass(frozen=True)
class ReviewSettings:
    bg_radius: int
    illum_floor: float
    smooth_sigma: float
    min_intensity: float
    snr_threshold: float
    channel_label: str = _HOST_CHANNEL_LABEL


class TcruziReviewPolicy:
    """Business rules for T. cruzi host/target review operations."""

    policy_id = "tcruzi.review_policy.v1"

    # ------------------------------------------------------------ command compat
    def resolve_manual_kind(self, kind_id: str) -> tuple[str, bool]:
        """Map a manual UI control kind to (base class id, flagellated)."""
        if kind_id == "amastigote":
            return "amastigote", False
        if kind_id == "trypomastigote":
            return "amastigote", True
        raise ValueError(f"Unknown target class: {kind_id}")

    def normalize_command(self, command: str) -> str:
        if command in _LEGACY_COMMANDS:
            return _LEGACY_COMMANDS[command]
        if command.startswith("add_target:"):
            return command
        if command.startswith("add_"):
            return f"add_target:{command[4:]}"
        if command.startswith("reclassify_target:"):
            return command
        if command.startswith("reclassify_"):
            return f"reclassify_target:{command[11:]}"
        return command

    # ------------------------------------------------------------ merge/write
    def prepare_merged_host(
        self,
        candidate: HostObject,
        labels: np.ndarray,
        field: Any,
        config: ConfigValues,
    ) -> Optional[HostObject]:
        cfg = config or DEFAULT_CONFIG
        area = int(candidate.geometry.area)
        solidity = float(candidate.geometry.solidity)
        if int(candidate.id) < 0:
            if area < int(cfg.border_blocker_min_area):
                return None
            if solidity < float(cfg.nuclei_min_solidity):
                return None
            candidate.equiv_radius = float(
                min(
                    math.sqrt(max(area, 0) / math.pi),
                    float(cfg.border_blocker_max_radius_px),
                )
            )
            return candidate
        if area < int(cfg.nuclei_min_area) or area > int(cfg.nuclei_max_area):
            return None
        if solidity < float(cfg.nuclei_min_solidity):
            return None
        return candidate

    def validate_drawn_host(
        self, host: HostObject, field: Any, config: ConfigValues
    ) -> bool:
        cfg = config or DEFAULT_CONFIG
        area = int(host.geometry.area)
        solidity = float(host.geometry.solidity)
        return bool(
            int(cfg.nuclei_min_area) <= area <= int(cfg.nuclei_max_area)
            and solidity >= float(cfg.nuclei_min_solidity)
        )

    def can_assign_host(
        self,
        host: HostObject,
        target: TargetObject,
        field: Any,
        config: ConfigValues,
    ) -> bool:
        cfg = config or DEFAULT_CONFIG
        if int(host.id) < 0:
            return bool(
                float(host.geometry.area) >= float(cfg.border_blocker_min_area)
                and float(host.geometry.solidity) >= float(cfg.nuclei_min_solidity)
            )
        return True

    def count_exclusion_reason(
        self,
        target: TargetObject,
        host: Optional[HostObject],
        field: Any,
        config: ConfigValues,
    ) -> Optional[str]:
        if host is None:
            return None
        if effective_border_state(host) == "out":
            return "excluded_border"
        return None

    # ------------------------------------------------------- optional hooks
    def border_uncertainty(
        self, host: HostObject, field: Any, config: ConfigValues
    ) -> tuple[bool, Optional[str]]:
        diag_unknown = bool(getattr(field, "membrane_unknown", False))
        if not diag_unknown:
            diagnostics = getattr(field, "diagnostics", None)
            if isinstance(diagnostics, dict):
                association = diagnostics.get("association")
                metrics = getattr(association, "metrics", None)
                if isinstance(metrics, dict):
                    diag_unknown = bool(metrics.get("membrane_unknown", False))
        reason = (
            BORDER_UNCERTAIN_REASON
            if diag_unknown and effective_border_state(host) == "out"
            else None
        )
        return diag_unknown, reason

    def merge_host_params(self, config: ConfigValues) -> dict[str, float]:
        cfg = config or DEFAULT_CONFIG
        return {
            "min_area": float(cfg.nuclei_min_area),
            "max_area": float(cfg.nuclei_max_area),
            "min_solidity": float(cfg.nuclei_min_solidity),
            "border_min_area": float(cfg.border_blocker_min_area),
            "border_max_radius": float(cfg.border_blocker_max_radius_px),
        }

    def merge_target_radius(self, target: TargetObject, config: ConfigValues) -> float:
        cfg = config or DEFAULT_CONFIG
        return float(
            min(
                16.0,
                max(
                    float(cfg.parasite_split_min_distance),
                    math.sqrt(max(float(target.geometry.area), 1.0) / math.pi) + 2.0,
                    6.0,
                ),
            )
        )

    def merge_target_dedup_radius(
        self, target: TargetObject, config: ConfigValues
    ) -> float:
        return self.merge_target_radius(target, config)

    def compute_stats(self, hosts, targets, border_hosts, config: ConfigValues):
        return compute_stats(hosts, targets, border_hosts)

    def review_nuclei_settings(
        self, config: Optional[ConfigValues] = None
    ) -> tuple[ReviewSettings, Any]:
        cfg = config or DEFAULT_CONFIG
        return (
            ReviewSettings(
                bg_radius=int(cfg.nuclei_bg_radius),
                illum_floor=float(cfg.nuclei_illum_floor),
                smooth_sigma=float(cfg.nuclei_smooth_sigma),
                min_intensity=float(cfg.nuclei_min_intensity),
                snr_threshold=float(cfg.nuclei_snr_threshold),
                channel_label=_HOST_CHANNEL_LABEL,
            ),
            extract_dominant_channel,
        )

    def resolve_config(self, config: Optional[ConfigValues]) -> ConfigValues:
        return config or DEFAULT_CONFIG

    def to_legacy_review_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        reverse = {
            new: old for old, new in self.legacy_review_keys().items()
        }
        legacy = {
            reverse.get(key, key): value for key, value in payload.items()
        }
        locked = legacy.get("locked_nucleus_states")
        if isinstance(locked, dict):
            legacy["locked_nucleus_states"] = {
                key: (
                    {
                        **{
                            inner: item
                            for inner, item in entry.items()
                            if inner != "uncertainty_reason"
                        },
                        "border_uncertain_reason": entry.get("uncertainty_reason"),
                    }
                    if isinstance(entry, dict)
                    and "uncertainty_reason" in entry
                    else entry
                )
                for key, entry in locked.items()
            }
        return legacy

    @staticmethod
    def legacy_review_keys() -> dict[str, str]:
        return {
            "excluded_nuclei": "excluded_hosts",
            "discarded_nuclei": "discarded_hosts",
            "discarded_nucleus_runs": "discarded_host_runs",
            "discarded_parasites": "discarded_targets",
            "created_nuclei": "created_hosts",
            "created_parasites": "created_targets",
            "locked_nuclei": "locked_hosts",
            "geometry_locked_nuclei": "geometry_locked_hosts",
            "locked_parasites": "locked_targets",
            "unassigned_parasites": "unassigned_targets",
            "manual_kind_parasites": "manual_kind_targets",
            "explicit_owner_parasites": "explicit_owner_targets",
            "locked_nucleus_states": "locked_host_states",
            "next_nucleus_id": "next_host_id",
            "next_parasite_id": "next_target_id",
            "moved_parasites": "moved_targets",
            "moved_parasite_origins": "moved_target_origins",
        }

    def migrate_legacy_review_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        migrated = dict(payload)
        legacy = {
            "excluded_nuclei": "excluded_hosts",
            "discarded_nuclei": "discarded_hosts",
            "discarded_nucleus_runs": "discarded_host_runs",
            "discarded_parasites": "discarded_targets",
            "created_nuclei": "created_hosts",
            "created_parasites": "created_targets",
            "locked_nuclei": "locked_hosts",
            "geometry_locked_nuclei": "geometry_locked_hosts",
            "locked_parasites": "locked_targets",
            "unassigned_parasites": "unassigned_targets",
            "manual_kind_parasites": "manual_kind_targets",
            "explicit_owner_parasites": "explicit_owner_targets",
            "locked_nucleus_states": "locked_host_states",
            "next_nucleus_id": "next_host_id",
            "next_parasite_id": "next_target_id",
            "moved_parasites": "moved_targets",
            "moved_parasite_origins": "moved_target_origins",
        }
        for old, new in legacy.items():
            if old in migrated and new not in migrated:
                migrated[new] = migrated.pop(old)
        locked = migrated.get("locked_host_states")
        if isinstance(locked, dict):
            new_locked = {}
            for key, value in locked.items():
                if isinstance(value, dict) and "border_uncertain_reason" in value:
                    item = dict(value)
                    item.setdefault(
                        "uncertainty_reason", item.pop("border_uncertain_reason")
                    )
                    new_locked[key] = item
                else:
                    new_locked[key] = value
            migrated["locked_host_states"] = new_locked
        return migrated


TCRUZI_REVIEW_POLICY = TcruziReviewPolicy()
