"""Configuration dataclasses for Trypanosoma cruzi detection and association."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class DetectionConfig:
    """Tunable parameters for traditional-CV nuclei/parasite detection & association."""

    # --- Phase 1a: CH1 Nuclei segmentation ---
    # Downsampled morphological opening radius (in full-res pixels) to estimate smooth background
    nuclei_bg_radius: int = 85
    # Illumination (vignetting) normalization floor (fraction of median background)
    nuclei_illum_floor: float = 0.22
    # Gaussian smoothing sigma before thresholding
    nuclei_smooth_sigma: float = 1.8
    # Multiplier on MAD-based noise estimate for foreground threshold (higher = stricter)
    nuclei_snr_threshold: float = 3.8
    # Absolute minimum corrected intensity (0-255 scale) to count as nucleus foreground
    nuclei_min_intensity: float = 6.0
    # Minimum / maximum nuclear area in pixels (60x oil 1360x1024)
    nuclei_min_area: int = 420
    nuclei_max_area: int = 28000
    # Minimum solidity to reject irregular debris / extreme mitotic fragments
    nuclei_min_solidity: float = 0.68
    # Distance transform smoothing sigma & peak min distance for splitting touching nuclei
    nuclei_split_smooth_sigma: float = 2.6
    nuclei_split_min_distance: int = 17
    # Exclude nuclei touching within this many pixels of the image border
    nuclei_border_margin: int = 2
    exclude_border_nuclei: bool = True

    # --- Phase 1b: CH2 Parasite detection & flagellum classification ---
    # Background subtraction Gaussian sigma for CH2
    parasite_bg_sigma: float = 25.0
    # High threshold (body core) = max(parasite_core_min_intensity, median + core_snr * MAD)
    parasite_core_snr: float = 7.5
    parasite_core_min_intensity: float = 22.0
    # Low threshold (tail/flagellum hysteresis mask)
    parasite_tail_snr: float = 2.6
    parasite_tail_min_intensity: float = 6.0
    # Minimum peak intensity (bg-subtracted) to accept a parasite detection
    parasite_min_peak_intensity: float = 28.0
    # Minimum / maximum area for a single parasite body core (pixels)
    parasite_min_area: int = 10
    parasite_max_single_area: int = 900
    # Minimum distance between local maxima when splitting dense amastigote clusters (24hpi)
    parasite_split_min_distance: int = 7
    parasite_split_smooth_sigma: float = 1.2

    # --- Flagellum (Trypomastigote vs Amastigote) conservative thresholds ---
    # True flagella have BOTH significant reach AND non-circularity (low enclosing_fill / high aspect / low solidity).
    # Round bright amastigotes with optical halos have high solidity (~0.95) & high enclosing_fill (~0.70+).
    flagellum_max_tail_length: float = 24.0  # max Euclidean reach from bright core centroid (px)
    flagellum_max_aspect_ratio: float = 2.35  # major_axis / minor_axis of full hysteresis component
    flagellum_min_solidity: float = 0.78  # solidity below this + tail reach -> flagellum (handles curved tails!)
    flagellum_max_enclosing_fill: float = 0.42  # tail_area / (pi * tail_len^2): circles ~0.75, tails ~0.08-0.30
    flagellum_max_major_axis: float = 36.0  # major axis length of full hysteresis component (px)
    flagellum_tail_area_ratio: float = 3.5

    # --- Phase 2: Cell-Parasite association ---
    # Maximum distance (in pixels) from a parasite centroid to the *boundary* of its nearest nucleus
    # to consider the parasite intracellular (inside the cell's unstained cytoplasm).
    # This is the distance at reference scale (reference_nucleus_radius_px); actual fields scale it
    # by median nuclear equivalent radius / reference_nucleus_radius_px.
    max_cytoplasm_distance_px: float = 95.0
    reference_nucleus_radius_px: float = 40.0
    cytoplasm_scale_min: float = 0.25
    cytoplasm_scale_max: float = 4.0
    # Border blockers: only nuclear-aspect components >= this area and solidity may block,
    # and their fallback geometric influence radius is capped.
    border_blocker_min_area: int = 1000
    border_blocker_max_radius_px: float = 60.0
    # Provisional M_far reference edge threshold (normalized by scale in a later ticket).
    border_reference_edge_px: float = 80.0
    border_geometric_fallback_px: float = 2.0
    # Parasites farther than this from every valid (non-border) nucleus are marked extracellular/uninfected
    # unless manually overridden by the human reviewer.
    require_near_nucleus_for_infection: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DetectionConfig":
        if not isinstance(data, dict):
            raise ValueError(
                f"Config payload must be a JSON object, got {type(data).__name__}"
            )
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = sorted(k for k in data if k not in valid_keys)
        if unknown:
            raise ValueError(f"Unknown config key(s): {', '.join(unknown)}")
        return cls(**data)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(target)

    @classmethod
    def load(cls, path: str | Path) -> "DetectionConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


CH1_PARAM_FIELDS: frozenset[str] = frozenset(
    {
        "nuclei_bg_radius",
        "nuclei_illum_floor",
        "nuclei_smooth_sigma",
        "nuclei_snr_threshold",
        "nuclei_min_intensity",
        "nuclei_min_area",
        "nuclei_max_area",
        "nuclei_min_solidity",
        "nuclei_split_smooth_sigma",
        "nuclei_split_min_distance",
        "nuclei_border_margin",
        "exclude_border_nuclei",
        "border_blocker_min_area",
        "border_blocker_max_radius_px",
    }
)

CH2_PARAM_FIELDS: frozenset[str] = frozenset(
    {
        "parasite_bg_sigma",
        "parasite_core_snr",
        "parasite_core_min_intensity",
        "parasite_tail_snr",
        "parasite_tail_min_intensity",
        "parasite_min_peak_intensity",
        "parasite_min_area",
        "parasite_max_single_area",
        "parasite_split_min_distance",
        "parasite_split_smooth_sigma",
        "flagellum_max_tail_length",
        "flagellum_max_aspect_ratio",
        "flagellum_min_solidity",
        "flagellum_max_enclosing_fill",
        "flagellum_max_major_axis",
        "flagellum_tail_area_ratio",
    }
)

ASSOC_PARAM_FIELDS: frozenset[str] = frozenset(
    {
        "max_cytoplasm_distance_px",
        "reference_nucleus_radius_px",
        "cytoplasm_scale_min",
        "cytoplasm_scale_max",
        "border_reference_edge_px",
        "border_geometric_fallback_px",
        "require_near_nucleus_for_infection",
    }
)


def changed_stages(
    old_cfg: DetectionConfig, new_cfg: DetectionConfig
) -> tuple[bool, bool, bool]:
    """Return ``(ch1_changed, ch2_changed, assoc_changed)`` between two configs."""
    ch1 = any(getattr(old_cfg, k) != getattr(new_cfg, k) for k in CH1_PARAM_FIELDS)
    ch2 = any(getattr(old_cfg, k) != getattr(new_cfg, k) for k in CH2_PARAM_FIELDS)
    assoc = any(getattr(old_cfg, k) != getattr(new_cfg, k) for k in ASSOC_PARAM_FIELDS)
    return ch1, ch2, assoc
