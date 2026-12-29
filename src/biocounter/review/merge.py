"""Generic redetection merge engine for review state."""

from __future__ import annotations

import copy
import math
from typing import Any, Optional

import cv2
import numpy as np
from skimage.measure import regionprops

from ..core.api import (
    ConfigValues,
    HostObject,
    TargetObject,
    center_in_region,
    field_shape,
    rasterize_nuclei_labels,
    rasterize_polygon_crop,
)


class MergeMixin:
    """Merge redetected objects while preserving human edits and locks."""

    def _merge_host_params(self, config: ConfigValues) -> dict[str, float]:
        policy = getattr(self.profile, "review_policy", None)
        hook = getattr(policy, "merge_host_params", None)
        if callable(hook):
            return hook(config)
        return {
            "min_area": 1.0,
            "max_area": float("inf"),
            "min_solidity": 0.0,
            "border_min_area": 1.0,
            "border_max_radius": 16.0,
        }

    def _merge_target_dedup_radius(
        self, target: TargetObject, config: ConfigValues
    ) -> float:
        policy = getattr(self.profile, "review_policy", None)
        hook = getattr(policy, "merge_target_dedup_radius", None)
        if callable(hook):
            return float(hook(target, config))
        return max(
            6.0,
            math.sqrt(max(float(target.geometry.area), 1.0) / math.pi) + 2.0,
        )

    def _protected_target_ids(self, result: Any) -> set[int]:
        """IDs of parasites backed by locks or any human edit."""
        protected: set[int] = set()
        for parasite in result.targets:
            pid = int(parasite.id)
            if (
                pid in self.locked_targets
                or parasite.host_id in self.locked_hosts
                or pid in self.created_targets
                or pid in self.discarded_targets
                or pid in self.manual_kind_targets
                or pid in self.explicit_owner_targets
                or pid in self.unassigned_targets
                or pid in self.moved_targets
                or bool(parasite.manual)
            ):
                protected.add(pid)
        return protected

    def _protected_host_ids(self, result: Any) -> set[int]:
        """IDs of nuclei/border blockers backed by locks, edits, or pinned hosts."""
        protected: set[int] = set()
        pinned_hosts: set[int] = set()
        for parasite in result.targets:
            pid = int(parasite.id)
            owner = parasite.host_id
            if owner is None:
                continue
            if (
                pid in self.explicit_owner_targets
                or pid in self.locked_targets
                or pid in self.discarded_targets
                or int(owner) in self.locked_hosts
                or (bool(parasite.manual) and pid not in self.unassigned_targets)
            ):
                pinned_hosts.add(int(owner))

        for nucleus in (*result.hosts, *result.border_hosts):
            nid = int(nucleus.id)
            if (
                nid in self.locked_hosts
                or nid in self.geometry_locked_hosts
                or nid in self.created_hosts
                or nid in self.excluded_hosts
                or nid in self.discarded_hosts
                or nid in self.territories
                or nid in pinned_hosts
                or bool(nucleus.manual)
                or nucleus.contour_xy is not None
            ):
                protected.add(nid)
        return protected

    def _active_valid_territory_mask(
        self, shape: tuple[int, int]
    ) -> Optional[np.ndarray]:
        """Boolean union mask of active, valid estimated territories."""
        mask: Optional[np.ndarray] = None
        for owner_id, points in self.territories.items():
            if (
                owner_id in self.discarded_hosts
                or owner_id in self.territories_needing_repair
            ):
                continue
            raster = rasterize_polygon_crop(points, shape)
            if raster is None:
                continue
            crop, x0, y0 = raster
            if mask is None:
                mask = np.zeros(shape, dtype=bool)
            mask[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] |= crop
        return mask

    def _merge_hosts(
        self,
        result: Any,
        old_cfg: ConfigValues,
        new_cfg: ConfigValues,
        fresh_hosts: list[HostObject],
        fresh_border_hosts: list[HostObject],
        fresh_host_labels: Optional[np.ndarray],
        image_shape: Optional[tuple[int, int]],
        region: Optional[np.ndarray] = None,
    ) -> None:
        protected_ids = self._protected_host_ids(result)
        had_decisions = not self.is_empty()
        if image_shape is not None:
            result.image_height = int(image_shape[0])
            result.image_width = int(image_shape[1])

        if not protected_ids and region is None:
            result.hosts = [copy.deepcopy(n) for n in fresh_hosts]
            result.border_hosts = [copy.deepcopy(b) for b in fresh_border_hosts]
            result.host_labels = (
                np.asarray(fresh_host_labels, dtype=np.int32).copy()
                if fresh_host_labels is not None
                else None
            )
            if had_decisions:
                highest = max(
                    (int(n.id) for n in result.hosts if int(n.id) > 0), default=0
                )
                self.next_host_id = max(int(self.next_host_id), highest + 1)
            valid_ids = {int(n.id) for n in result.hosts} | {
                int(b.id) for b in result.border_hosts
            }
            for parasite in result.targets:
                if (
                    parasite.host_id is not None
                    and int(parasite.host_id) not in valid_ids
                ):
                    parasite.host_id = None
            return

        old_labels = result.ensure_host_labels(old_cfg)
        if fresh_host_labels is not None:
            fresh_labels = np.asarray(fresh_host_labels, dtype=np.int32)
            shape = (int(fresh_labels.shape[0]), int(fresh_labels.shape[1]))
        elif image_shape is not None:
            shape = (int(image_shape[0]), int(image_shape[1]))
            fresh_labels = rasterize_nuclei_labels(
                fresh_hosts, fresh_border_hosts, shape, new_cfg
            )
            if fresh_labels is None:
                fresh_labels = np.zeros(shape, dtype=np.int32)
        elif old_labels is not None:
            shape = (int(old_labels.shape[0]), int(old_labels.shape[1]))
            fresh_labels = rasterize_nuclei_labels(
                fresh_hosts, fresh_border_hosts, shape, new_cfg
            )
            if fresh_labels is None:
                fresh_labels = np.zeros(shape, dtype=np.int32)
        else:
            raise ValueError("Cannot merge host detections without an image shape.")

        if old_labels is not None and old_labels.shape != shape:
            raise ValueError(
                f"Re-detected host shape {shape} does not match existing field shape {old_labels.shape}."
            )

        height, width = shape
        merged_labels = np.zeros(shape, dtype=np.int32)
        protected_mask = np.zeros(shape, dtype=bool)

        if region is not None:
            if region.shape != shape:
                raise ValueError(
                    f"Redetection region shape {region.shape} does not match "
                    f"image shape {shape}."
                )
            # Selection is center-based, matching canvas lasso selection:
            # objects centered outside the region stay untouched in full, while
            # selected objects centered inside are replaced even when the
            # lasso boundary cuts their existing mask or an outside parasite
            # links to them.  Manual/explicit host pins are already protected
            # by _protected_nucleus_ids; automatic outside links are rebound
            # to matching replacement objects below instead of blocking
            # redetection of the selected host.
            for existing in (*result.hosts, *result.border_hosts):
                if not center_in_region(
                    region,
                    float(existing.x),
                    float(existing.y),
                    height,
                    width,
                ):
                    protected_ids.add(int(existing.id))

        kept_nuclei = [
            copy.deepcopy(n) for n in result.hosts if int(n.id) in protected_ids
        ]
        kept_borders = [
            copy.deepcopy(b)
            for b in result.border_hosts
            if int(b.id) in protected_ids
        ]

        # Seed kept masks if the legacy result lacked a cached label map.
        if old_labels is None:
            old_labels = rasterize_nuclei_labels(
                kept_nuclei, kept_borders, shape, old_cfg
            )

        linked_removed_hosts: set[int] = set()
        if region is not None:
            existing_ids = {
                int(obj.id) for obj in (*result.hosts, *result.border_hosts)
            }
            linked_removed_hosts = {
                int(parasite.host_id)
                for parasite in result.targets
                if parasite.host_id is not None
                and int(parasite.host_id) in existing_ids
                and int(parasite.host_id) not in protected_ids
            }
        old_host_counts: dict[int, int] = {}
        if linked_removed_hosts and old_labels is not None:
            old_label_values, old_label_counts = np.unique(
                old_labels, return_counts=True
            )
            old_host_counts = {
                int(value): int(count)
                for value, count in zip(old_label_values, old_label_counts)
                if int(value) in linked_removed_hosts
            }
        best_host_matches: dict[int, tuple[float, int]] = {}

        def _track_host_rebind(mask: np.ndarray, new_id: int) -> None:
            if not old_host_counts or old_labels is None:
                return
            values, counts = np.unique(old_labels[mask], return_counts=True)
            new_total = int(np.count_nonzero(mask))
            for value, count in zip(values.tolist(), counts.tolist()):
                old_id = int(value)
                old_total = old_host_counts.get(old_id)
                if old_total is None:
                    continue
                overlap = int(count)
                denom = min(old_total, new_total)
                ratio = overlap / float(max(denom, 1))
                if ratio > best_host_matches.get(old_id, (0.0, -1))[0]:
                    best_host_matches[old_id] = (ratio, int(new_id))

        # Copy active protected masks first, preserving exact IDs and footprints.
        if old_labels is not None:
            for nid in sorted(protected_ids - self.discarded_hosts):
                mask = old_labels == nid
                if np.any(mask):
                    merged_labels[mask] = nid
                    protected_mask |= mask
        # Suppress fresh re-detection over discarded footprints and preserve
        # unarchived discarded masks so Restore still recovers exact pixels.
        for nid in sorted(protected_ids & self.discarded_hosts):
            archived = self.discarded_nucleus_mask(nid)
            if archived is not None:
                crop, x0, y0 = archived
                y1 = min(height, y0 + crop.shape[0])
                x1 = min(width, x0 + crop.shape[1])
                if y1 > y0 and x1 > x0:
                    protected_mask[y0:y1, x0:x1] |= (
                        crop[: y1 - y0, : x1 - x0] != 0
                    )
            elif old_labels is not None:
                dmask = old_labels == nid
                if np.any(dmask):
                    protected_mask |= dmask
                    merged_labels[dmask & (merged_labels == 0)] = nid
        territory_mask = self._active_valid_territory_mask(shape)
        next_pos_id = max(
            int(self.next_host_id),
            max((int(n.id) for n in result.hosts if int(n.id) > 0), default=0) + 1,
        )
        next_neg_id = (
            min((int(b.id) for b in result.border_hosts if int(b.id) < 0), default=0) - 1
        )
        dilate_kernel = np.ones((3, 3), dtype=np.uint8)

        def _candidate_mask(cand: HostObject) -> Optional[np.ndarray]:
            cx = int(round(float(cand.x)))
            cy = int(round(float(cand.y)))
            if region is not None and not (
                0 <= cy < height
                and 0 <= cx < width
                and bool(region[cy, cx])
            ):
                return None
            if 0 <= cy < height and 0 <= cx < width and protected_mask[cy, cx]:
                return None
            fmask = fresh_labels == int(cand.id)
            total_px = int(np.count_nonzero(fmask))
            if total_px == 0:
                return None
            overlap_px = int(np.count_nonzero(fmask & protected_mask))
            if overlap_px / float(total_px) >= 0.25:
                return None
            clipped = fmask & (merged_labels == 0) & (~protected_mask)
            if not np.any(clipped):
                return None
            # Keep only the largest connected component after clipping.
            num_cc, cc_map = cv2.connectedComponents(
                clipped.astype(np.uint8), connectivity=8
            )
            if num_cc > 2:
                counts = np.bincount(cc_map.ravel())
                counts[0] = 0
                clipped = cc_map == int(np.argmax(counts))
            if territory_mask is not None and np.any(clipped & territory_mask):
                return None
            return clipped

        added_nuclei: list[HostObject] = []
        host_params = self._merge_host_params(new_cfg)
        min_interior_area = int(host_params["min_area"])
        max_interior_area = int(host_params["max_area"])
        min_solidity = float(host_params["min_solidity"])
        for cand in fresh_hosts:
            clipped = _candidate_mask(cand)
            if clipped is None:
                continue
            ys, xs = np.nonzero(clipped)
            area = int(xs.size)
            if area < min_interior_area or area > max_interior_area:
                continue
            x, y = float(xs.mean()), float(ys.mean())
            if not center_in_region(region, x, y, height, width):
                continue
            binary = clipped.astype(np.uint8)
            solidity = float(regionprops(binary)[0].solidity)
            if solidity < min_solidity:
                continue
            fresh_copy = copy.deepcopy(cand)
            fresh_copy.id = next_pos_id
            next_pos_id += 1
            fresh_copy.x, fresh_copy.y = x, y
            fresh_copy.area = area
            fresh_copy.equiv_radius = float(math.sqrt(area / math.pi))
            fresh_copy.solidity = solidity
            fresh_copy.contour_xy = None
            fresh_copy.manual = False
            merged_labels[clipped] = fresh_copy.id
            _track_host_rebind(clipped, fresh_copy.id)
            added_nuclei.append(fresh_copy)

        added_borders: list[HostObject] = []
        for cand in fresh_border_hosts:
            clipped = _candidate_mask(cand)
            if clipped is None:
                continue
            ys, xs = np.nonzero(clipped)
            area = int(xs.size)
            if area < int(host_params["border_min_area"]):
                continue
            x, y = float(xs.mean()), float(ys.mean())
            if not center_in_region(region, x, y, height, width):
                continue
            binary = clipped.astype(np.uint8)
            solidity = float(regionprops(binary)[0].solidity)
            if solidity < min_solidity:
                continue
            # Production association groups 8-adjacent negative labels together.
            adjacent = cv2.dilate(binary, dilate_kernel)
            if np.any((adjacent != 0) & (merged_labels < 0)):
                continue
            fresh_copy = copy.deepcopy(cand)
            fresh_copy.id = next_neg_id
            next_neg_id -= 1
            fresh_copy.x, fresh_copy.y = x, y
            fresh_copy.area = area
            fresh_copy.equiv_radius = float(
                min(math.sqrt(area / math.pi), float(host_params["border_max_radius"]))
            )
            fresh_copy.solidity = solidity
            fresh_copy.contour_xy = None
            fresh_copy.manual = False
            merged_labels[clipped] = fresh_copy.id
            _track_host_rebind(clipped, fresh_copy.id)
            added_borders.append(fresh_copy)

        result.hosts = kept_nuclei + added_nuclei
        result.border_hosts = kept_borders + added_borders
        result.host_labels = merged_labels
        self.next_host_id = max(int(self.next_host_id), next_pos_id)

        host_rebind = {
            old_id: new_id
            for old_id, (ratio, new_id) in best_host_matches.items()
            if ratio >= 0.5
        }
        if host_rebind:
            for parasite in result.targets:
                owner = parasite.host_id
                if owner is not None and int(owner) in host_rebind:
                    parasite.host_id = host_rebind[int(owner)]

        # Clear stale automatic owner references to replaced unprotected nuclei.
        valid_ids = {int(n.id) for n in result.hosts} | {
            int(b.id) for b in result.border_hosts
        }
        for parasite in result.targets:
            if (
                parasite.host_id is not None
                and int(parasite.host_id) not in valid_ids
            ):
                parasite.host_id = None
        self.refresh_territories_needing_repair(result)

    def _merge_targets(
        self,
        result: Any,
        new_cfg: ConfigValues,
        fresh_targets: list[TargetObject],
        region: Optional[np.ndarray] = None,
    ) -> None:
        protected_ids = self._protected_target_ids(result)
        had_decisions = not self.is_empty()
        height = width = 0
        if region is not None:
            shape = field_shape(result)
            if shape is None:
                shape = (int(region.shape[0]), int(region.shape[1]))
            if region.shape != shape:
                raise ValueError(
                    f"Redetection region shape {region.shape} does not match "
                    f"image shape {shape}."
                )
            height, width = shape
            for parasite in result.targets:
                if not center_in_region(
                    region,
                    float(parasite.x),
                    float(parasite.y),
                    height,
                    width,
                ):
                    protected_ids.add(int(parasite.id))
        if not protected_ids and region is None:
            result.targets = [copy.deepcopy(p) for p in fresh_targets]
            if had_decisions:
                highest = max(
                    (int(p.id) for p in result.targets if int(p.id) > 0), default=0
                )
                self.next_target_id = max(int(self.next_target_id), highest + 1)
            return

        kept_parasites = [
            copy.deepcopy(p) for p in result.targets if int(p.id) in protected_ids
        ]
        dedup_targets: list[tuple[float, float, float]] = []
        for kp in kept_parasites:
            radius = self._merge_target_dedup_radius(kp, new_cfg)
            dedup_targets.append((float(kp.x), float(kp.y), radius))
            origin = self.moved_target_origins.get(int(kp.id))
            if origin is not None:
                dedup_targets.append((float(origin[0]), float(origin[1]), radius))
        next_pid = max(
            int(self.next_target_id),
            max((int(p.id) for p in result.targets if int(p.id) > 0), default=0) + 1,
        )
        added_parasites: list[TargetObject] = []
        for cand in fresh_targets:
            fx, fy = float(cand.x), float(cand.y)
            if region is not None and not center_in_region(
                region, fx, fy, height, width
            ):
                continue
            if any(
                math.hypot(fx - kx, fy - ky) <= radius
                for kx, ky, radius in dedup_targets
            ):
                continue
            fresh_copy = copy.deepcopy(cand)
            fresh_copy.id = next_pid
            next_pid += 1
            fresh_copy.host_id = None
            fresh_copy.manual = False
            added_parasites.append(fresh_copy)

        result.targets = kept_parasites + added_parasites
        self.next_target_id = max(int(self.next_target_id), next_pid)

    def merge_redetection(
        self,
        result: Any,
        config: ConfigValues,
        *,
        fresh_hosts: Optional[list[HostObject]] = None,
        fresh_border_hosts: Optional[list[HostObject]] = None,
        fresh_host_labels: Optional[np.ndarray] = None,
        fresh_targets: Optional[list[TargetObject]] = None,
        image_shape: Optional[tuple[int, int]] = None,
        region: Optional[np.ndarray] = None,
        fresh_nuclei: Optional[list[HostObject]] = None,
        fresh_border_nuclei: Optional[list[HostObject]] = None,
        fresh_nuclei_labels: Optional[np.ndarray] = None,
        fresh_parasites: Optional[list[TargetObject]] = None,
    ):
        """Merge fresh detections while preserving locks and human edits.

        Legacy keyword names are accepted while flat UI modules migrate.
        Any stage passed as ``None`` is left untouched.  When ``region`` is a
        boolean image-shape mask, existing objects centered outside it stay
        protected and only regional targets are re-associated.
        """
        if fresh_hosts is None:
            fresh_hosts = fresh_nuclei
        if fresh_border_hosts is None:
            fresh_border_hosts = fresh_border_nuclei
        if fresh_host_labels is None:
            fresh_host_labels = fresh_nuclei_labels
        if fresh_targets is None:
            fresh_targets = fresh_parasites
        if region is not None:
            if (
                not isinstance(region, np.ndarray)
                or region.dtype != np.bool_
                or region.ndim != 2
            ):
                raise ValueError(
                    "Redetection region must be a 2D boolean numpy mask."
                )
            shape_candidates: list[tuple[int, int]] = []
            if image_shape is not None:
                shape_candidates.append((int(image_shape[0]), int(image_shape[1])))
            existing_shape = field_shape(result)
            if existing_shape is not None:
                shape_candidates.append(existing_shape)
            if fresh_host_labels is not None:
                labels_array = np.asarray(fresh_host_labels)
                if labels_array.ndim == 2:
                    shape_candidates.append(
                        (int(labels_array.shape[0]), int(labels_array.shape[1]))
                    )
            if not shape_candidates:
                raise ValueError(
                    "Cannot merge a redetection region without an image shape."
                )
            for candidate in shape_candidates:
                if tuple(region.shape) != candidate:
                    raise ValueError(
                        f"Redetection region shape {region.shape} does not match "
                        f"image shape {candidate}."
                    )
        old_cfg = copy.deepcopy(self._resolve_config(None, result))
        new_cfg = copy.deepcopy(config)
        added_nucleus_ids: set[int] = set()
        if fresh_hosts is not None:
            if region is not None:
                before_nucleus_ids = {
                    int(n.id) for n in (*result.hosts, *result.border_hosts)
                }
            self._merge_hosts(
                result,
                old_cfg,
                new_cfg,
                fresh_hosts,
                list(fresh_border_hosts or []),
                fresh_host_labels,
                image_shape,
                region,
            )
            if region is not None:
                added_nucleus_ids = {
                    int(n.id) for n in (*result.hosts, *result.border_hosts)
                } - before_nucleus_ids
        if fresh_targets is not None:
            self._merge_targets(result, new_cfg, fresh_targets, region)
        if image_shape is not None and (
            int(getattr(result, "image_height", 0) or 0) <= 0
            or int(getattr(result, "image_width", 0) or 0) <= 0
        ):
            result.image_height = int(image_shape[0])
            result.image_width = int(image_shape[1])
        if region is not None:
            shape = field_shape(result)
            if shape is None:
                raise ValueError(
                    "Cannot merge a redetection region without an image shape."
                )
            height, width = shape
            regional_ids = {
                int(parasite.id)
                for parasite in result.targets
                if center_in_region(
                    region,
                    float(parasite.x),
                    float(parasite.y),
                    height,
                    width,
                )
            }
            stats = self.recalculate(
                result,
                new_cfg,
                parasite_ids=regional_ids,
                border_ids=added_nucleus_ids,
            )
        else:
            stats = self.recalculate(result, new_cfg)
        self.validate_against(result)
        return stats
