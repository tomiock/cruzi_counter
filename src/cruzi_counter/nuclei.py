"""Phase 1a: Traditional CV segmentation & counting of COLO-680N nuclei from CH1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Optional
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

from .config import DetectionConfig
from .io_utils import extract_dominant_channel


@dataclass
class NucleusDetection:
    """Single detected host cell nucleus."""

    id: int  # 1-based label
    x: float  # centroid x (col)
    y: float  # centroid y (row)
    area: int
    equiv_radius: float
    solidity: float
    mean_intensity: float
    touches_border: bool = False
    manual: bool = False  # True if added by human reviewer
    # None means legacy/default: negative or border-touching entries are out, accepted nuclei in.
    border_state: Optional[str] = None
    border_uncertain_reason: Optional[str] = None
    membrane_unknown: bool = False
    contour_xy: Optional[list[tuple[float, float]]] = None

    def to_dict(self) -> dict:
        payload = {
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
        if self.border_uncertain_reason is not None:
            payload["border_uncertain_reason"] = self.border_uncertain_reason
        if self.membrane_unknown:
            payload["membrane_unknown"] = True
        if self.contour_xy is not None:
            payload["contour_xy"] = [[float(x), float(y)] for x, y in self.contour_xy]
        return payload

    def move_to(self, x: float, y: float) -> None:
        """Move the nucleus and keep its absolute-coordinate contour in sync."""
        new_x = float(x)
        new_y = float(y)
        dx = new_x - float(self.x)
        dy = new_y - float(self.y)
        self.x = new_x
        self.y = new_y
        if self.contour_xy is not None:
            self.contour_xy = [
                (float(px) + dx, float(py) + dy) for px, py in self.contour_xy
            ]

    def resize_radius(self, radius: float) -> None:
        """Set equivalent radius/area and scale any contour around the centroid."""
        new_radius = float(radius)
        old_radius = float(self.equiv_radius)
        if self.contour_xy is not None:
            if old_radius > 0.0:
                factor = new_radius / old_radius
                self.contour_xy = [
                    (
                        float(self.x) + (float(px) - float(self.x)) * factor,
                        float(self.y) + (float(py) - float(self.y)) * factor,
                    )
                    for px, py in self.contour_xy
                ]
            else:
                self.contour_xy = None
        self.equiv_radius = new_radius
        self.area = int(round(np.pi * new_radius * new_radius))

    @classmethod
    def from_dict(cls, d: dict) -> "NucleusDetection":
        contour_raw = d.get("contour_xy")
        contour = (
            [(float(pt[0]), float(pt[1])) for pt in contour_raw]
            if contour_raw
            else None
        )
        return cls(
            id=int(d["id"]),
            x=float(d["x"]),
            y=float(d["y"]),
            area=int(d.get("area", 1500)),
            equiv_radius=float(d.get("equiv_radius", 22.0)),
            solidity=float(d.get("solidity", 1.0)),
            mean_intensity=float(d.get("mean_intensity", 50.0)),
            touches_border=bool(d.get("touches_border", False)),
            manual=bool(d.get("manual", False)),
            border_state=d.get("border_state"),
            border_uncertain_reason=d.get("border_uncertain_reason"),
            membrane_unknown=bool(d.get("membrane_unknown", False)),
            contour_xy=contour,
        )


@dataclass
class NucleiDiagnostics:
    """Optional low-cost diagnostics for the nuclei segmentation stage."""

    sigma_noise: float = 0.0
    threshold: float = 0.0
    n_binary_cc: int = 0
    n_peaks: int = 0
    n_multi_peak_cc: int = 0
    n_candidates: int = 0
    n_selected: int = 0
    n_border_owned: int = 0
    n_out_of_range: int = 0
    n_low_solidity: int = 0
    ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _estimate_background_and_illumination(
    gray: np.ndarray, bg_radius: int
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate smooth additive background and multiplicative vignetting envelope.

    Uses a 4x downsampled morphological opening (rolling-ball approximation) so
    even giant 140px nuclei do not leak into the background estimate, while running in ~3ms on CPU.
    """
    h, w = gray.shape
    scale = 4
    small_w = max(16, w // scale)
    small_h = max(16, h // scale)
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

    k = max(5, int(round(bg_radius / scale)) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_OPEN, kernel)
    # Smooth out morphological facets
    sigma_s = max(3.0, k * 0.35)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=sigma_s, sigmaY=sigma_s)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Smooth illumination envelope: large Gaussian of background (normalized to median=1)
    illum_med = float(np.median(bg))
    if illum_med > 2.0:
        illum = bg / illum_med
    else:
        illum = np.ones_like(bg, dtype=np.float32)

    return bg, illum


def segment_nuclei(
    ch1_rgb: np.ndarray,
    config: DetectionConfig | None = None,
    return_diagnostics: bool = False,
) -> (
    tuple[list[NucleusDetection], np.ndarray]
    | tuple[list[NucleusDetection], np.ndarray, NucleiDiagnostics]
):
    """Segment COLO-680N nuclei from CH1 image using vignetting-corrected watershed.

    Returns:
        (detections, label_mask) where label_mask has integer IDs matching NucleusDetection.id
        (0 = background; excluded border nuclei are removed from label_mask).
    """
    t0 = perf_counter()
    cfg = config or DetectionConfig()
    gray = extract_dominant_channel(ch1_rgb)
    h, w = gray.shape

    # 1. Flat-field / vignetting correction so faint corner nuclei match center nuclei
    bg, illum = _estimate_background_and_illumination(gray, cfg.nuclei_bg_radius)
    fg = np.maximum(gray - bg, 0.0)
    gain = np.clip(illum, cfg.nuclei_illum_floor, 1.8)
    fg_corr = fg / gain

    # 2. Gentle Gaussian smoothing to suppress camera shot noise
    smooth = cv2.GaussianBlur(
        fg_corr, (0, 0), sigmaX=cfg.nuclei_smooth_sigma, sigmaY=cfg.nuclei_smooth_sigma
    )

    # 3. Robust noise floor (MAD on lower 65% of pixels, which are guaranteed background)
    low_pixels = smooth[smooth <= np.percentile(smooth, 65)]
    med = float(np.median(low_pixels)) if low_pixels.size else 0.0
    mad = float(np.median(np.abs(low_pixels - med))) if low_pixels.size else 1.0
    sigma_noise = max(1.4826 * mad, 0.75)
    thresh = max(cfg.nuclei_min_intensity, med + cfg.nuclei_snr_threshold * sigma_noise)
    diag = NucleiDiagnostics(sigma_noise=float(sigma_noise), threshold=float(thresh))

    binary = smooth > thresh

    # 4. Morphological cleanup: fill dark nucleoli holes & remove tiny specks
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN, k_small) > 0
    binary = ndi.binary_fill_holes(binary)
    binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, k_small) > 0
    binary = ndi.binary_fill_holes(binary)

    if not np.any(binary):
        diag.ms = (perf_counter() - t0) * 1000.0
        if return_diagnostics:
            return [], np.zeros((h, w), dtype=np.int32), diag
        return [], np.zeros((h, w), dtype=np.int32)

    # 5. Distance-transform watershed to split touching nuclei without over-splitting giant nuclei
    dist = ndi.distance_transform_edt(binary)
    dist_smooth = ndi.gaussian_filter(dist, sigma=cfg.nuclei_split_smooth_sigma)

    coords = peak_local_max(
        dist_smooth,
        min_distance=cfg.nuclei_split_min_distance,
        threshold_abs=6.0,
        labels=binary.astype(np.int32),
    )
    cc_labels, n_cc = ndi.label(binary)
    diag.n_binary_cc = int(n_cc)
    diag.n_peaks = int(len(coords))
    if return_diagnostics and len(coords) > 0:
        peak_cc = cc_labels[coords[:, 0], coords[:, 1]]
        _, peak_counts = np.unique(peak_cc[peak_cc > 0], return_counts=True)
        diag.n_multi_peak_cc = int(np.sum(peak_counts > 1))

    markers = np.zeros((h, w), dtype=np.int32)
    if len(coords) > 0:
        for idx, (r, c) in enumerate(coords, start=1):
            markers[r, c] = idx
        # Ensure every connected component in `binary` has at least one marker (for small dim nuclei)
        next_id = len(coords) + 1
        for cc_id in range(1, n_cc + 1):
            cc_mask = cc_labels == cc_id
            if not np.any(markers[cc_mask]):
                sub_dist = np.where(cc_mask, dist, -1.0)
                r_max, c_max = np.unravel_index(int(np.argmax(sub_dist)), sub_dist.shape)
                markers[r_max, c_max] = next_id
                next_id += 1
        raw_labels = watershed(-dist_smooth, markers, mask=binary)
    else:
        raw_labels = cc_labels

    # 6. Filter by border exclusion, area, and solidity
    # Border nuclei are marked -1 in clean_labels BEFORE area/solidity rejections so
    # their surrounding amastigotes are never falsely stolen by interior cells.
    # `regionprops` bbox max_r/max_c are exclusive, hence the strict `>` comparisons
    # against `h - margin` / `w - margin`; `margin` is the border band width in pixels
    # (pixels at distance < margin from any edge are excluded; margin=0 excludes none).
    margin = cfg.nuclei_border_margin
    tiny_noise_area = max(25, cfg.nuclei_min_area // 8)
    detections: list[NucleusDetection] = []
    clean_labels = np.zeros((h, w), dtype=np.int32)

    # Sort deterministically top-to-bottom, left-to-right (in coarse rows) for readable numbering
    props = regionprops(raw_labels, intensity_image=fg_corr)
    diag.n_candidates = int(len(props))
    valid_props = []
    for p in props:
        area = int(p.area)
        min_r, min_c, max_r, max_c = p.bbox
        touches_border = (
            min_r < margin
            or min_c < margin
            or max_r > h - margin
            or max_c > w - margin
        )
        if cfg.exclude_border_nuclei and touches_border and area >= tiny_noise_area:
            clean_labels[raw_labels == p.label] = -1
            diag.n_border_owned += 1
            continue
        if area < cfg.nuclei_min_area or area > cfg.nuclei_max_area:
            diag.n_out_of_range += 1
            continue
        if float(p.solidity) < cfg.nuclei_min_solidity:
            diag.n_low_solidity += 1
            continue
        valid_props.append((p, touches_border))

    valid_props.sort(key=lambda item: (int(item[0].centroid[0] // 80), item[0].centroid[1]))
    diag.n_selected = int(len(valid_props))

    for new_id, (p, touches_border) in enumerate(valid_props, start=1):
        cy, cx = p.centroid
        equiv_r = float(np.sqrt(p.area / np.pi))
        clean_labels[raw_labels == p.label] = new_id
        detections.append(
            NucleusDetection(
                id=new_id,
                x=float(cx),
                y=float(cy),
                area=int(p.area),
                equiv_radius=equiv_r,
                solidity=float(p.solidity),
                mean_intensity=float(p.intensity_mean),
                touches_border=touches_border,
                manual=False,
            )
        )

    diag.ms = (perf_counter() - t0) * 1000.0
    if return_diagnostics:
        return detections, clean_labels, diag
    return detections, clean_labels


def extract_border_nuclei(
    clean_labels: np.ndarray,
    config: DetectionConfig | None = None,
    *,
    return_label_map: bool = False,
) -> list[NucleusDetection] | tuple[list[NucleusDetection], np.ndarray]:
    """Extract nuclear-aspect border blockers and optionally a remapped label image.

    Only components with nuclear aspect (area >= border_blocker_min_area and
    solidity >= nuclei_min_solidity) are blockers. Tiny/non-nuclear border fragments
    remain background and cannot steal parasites from interior cells. When
    ``return_label_map`` is True the returned map has positive accepted-nucleus ids
    and distinct negative ids matching the returned blockers; non-qualifying border
    pixels are zeroed.
    """
    cfg = config or DetectionConfig()
    border_mask = clean_labels < 0
    assoc_labels = clean_labels
    if not np.any(border_mask):
        return ([], assoc_labels) if return_label_map else []
    cc_labels, _ = ndi.label(border_mask, structure=np.ones((3, 3), dtype=int))
    blockers: list[NucleusDetection] = []
    assoc_labels = np.zeros_like(clean_labels, dtype=np.int32)
    accepted = clean_labels > 0
    assoc_labels[accepted] = clean_labels[accepted]
    for p in regionprops(cc_labels):
        if int(p.area) < cfg.border_blocker_min_area:
            continue
        if float(p.solidity) < cfg.nuclei_min_solidity:
            continue
        idx = len(blockers) + 1
        cy, cx = p.centroid
        blockers.append(
            NucleusDetection(
                id=-idx,
                x=float(cx),
                y=float(cy),
                area=int(p.area),
                equiv_radius=float(
                    min(np.sqrt(p.area / np.pi), cfg.border_blocker_max_radius_px)
                ),
                solidity=float(p.solidity),
                mean_intensity=0.0,
                touches_border=True,
                manual=False,
                border_state="out",
            )
        )
        assoc_labels[cc_labels == p.label] = -idx
    return (blockers, assoc_labels) if return_label_map else blockers


def rasterize_nuclei_labels(
    nuclei: list[NucleusDetection],
    border_nuclei: list[NucleusDetection] | None = None,
    image_shape: tuple[int, int] | None = None,
    config: DetectionConfig | None = None,
) -> Optional[np.ndarray]:
    """Deterministic label raster for legacy sessions that predate persisted labels.

    Uses contour polygons when present, otherwise the reported equivalent-radius disk.
    This is a compatibility fallback only; normal analyses always persist exact labels.
    """
    if image_shape is None:
        return None
    cfg = config or DetectionConfig()
    h, w = int(image_shape[0]), int(image_shape[1])
    labels = np.zeros((h, w), dtype=np.int32)

    def _draw(item: NucleusDetection, radius: float) -> None:
        if item.contour_xy is not None and len(item.contour_xy) >= 3:
            pts = np.round(np.asarray(item.contour_xy, dtype=np.float32)).astype(np.int32)
            cv2.fillPoly(labels, [pts.reshape(-1, 1, 2)], int(item.id))
        else:
            cv2.circle(
                labels,
                (int(round(item.x)), int(round(item.y))),
                max(1, int(round(radius))),
                int(item.id),
                thickness=-1,
            )

    for blocker in border_nuclei or []:
        if blocker.area < cfg.border_blocker_min_area:
            continue
        if blocker.solidity < cfg.nuclei_min_solidity:
            continue
        _draw(blocker, min(blocker.equiv_radius, cfg.border_blocker_max_radius_px))
    for nucleus in nuclei:
        _draw(nucleus, nucleus.equiv_radius)
    return labels
