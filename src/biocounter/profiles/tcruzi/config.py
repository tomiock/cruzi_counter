"""T. cruzi profile configuration schema (42 fields across four stages)."""

from __future__ import annotations

from ...core.api import ConfigFieldSpec, ConfigGroupSpec, ConfigSchema, ConfigValues

CONFIG_SCHEMA = ConfigSchema(
    fields=(
        # CH1 host detection (14 fields)
        ConfigFieldSpec(
            "nuclei_bg_radius", "int", 85, "host_detection", "CH1",
            "Background radius", 20, 300, 5,
        ),
        ConfigFieldSpec(
            "nuclei_illum_floor", "float", 0.22, "host_detection", "CH1",
            "Illumination floor", 0.10, 0.50, 0.01,
            help="Safe range 0.10-0.50 for CH1 multiplicative illumination compensation.",
        ),
        ConfigFieldSpec(
            "nuclei_smooth_sigma", "float", 1.8, "host_detection", "CH1",
            "Smoothing sigma", 0.5, 6.0, 0.1,
        ),
        ConfigFieldSpec(
            "nuclei_snr_threshold", "float", 3.8, "host_detection", "CH1",
            "SNR threshold", 1.0, 12.0, 0.1,
        ),
        ConfigFieldSpec(
            "nuclei_min_intensity", "float", 6.0, "host_detection", "CH1",
            "Minimum intensity", 0.0, 80.0, 1.0,
        ),
        ConfigFieldSpec(
            "nuclei_min_area", "int", 420, "host_detection", "CH1",
            "Minimum area (px)", 50, 10000, 10,
        ),
        ConfigFieldSpec(
            "nuclei_max_area", "int", 28000, "host_detection", "CH1",
            "Maximum area (px)", 500, 100000, 100,
        ),
        ConfigFieldSpec(
            "nuclei_min_solidity", "float", 0.68, "host_detection", "CH1",
            "Minimum solidity", 0.1, 1.0, 0.01,
        ),
        ConfigFieldSpec(
            "nuclei_split_smooth_sigma", "float", 2.6, "host_detection", "CH1",
            "Split smoothing sigma", 0.5, 8.0, 0.1,
        ),
        ConfigFieldSpec(
            "nuclei_split_min_distance", "int", 17, "host_detection", "CH1",
            "Split peak distance", 3, 80, 1,
        ),
        ConfigFieldSpec(
            "nuclei_border_margin", "int", 2, "host_detection", "CH1",
            "Border margin (px)", 0, 50, 1,
        ),
        ConfigFieldSpec(
            "exclude_border_nuclei", "bool", True, "host_detection", "CH1",
            "Exclude border nuclei",
        ),
        ConfigFieldSpec(
            "border_blocker_min_area", "int", 1000, "host_detection", "CH1",
            "Border blocker min area", 0, 100000, 50,
        ),
        ConfigFieldSpec(
            "border_blocker_max_radius_px", "float", 60.0, "host_detection", "CH1",
            "Border blocker max radius", 1.0, 500.0, 1.0,
        ),
        # CH2 target detection (12 fields)
        ConfigFieldSpec(
            "parasite_illumination_compensation", "bool", False,
            "target_detection", "CH2", "Illumination compensation (CH2)",
            help=(
                "Opt-in multiplicative illumination correction for CH2. "
                "Enabling changes counts and requires re-baseline/re-baselining; "
                "default off preserves parity and goldens."
            ),
        ),
        ConfigFieldSpec(
            "parasite_illum_floor", "float", 0.50,
            "target_detection", "CH2", "Illumination floor (CH2)",
            0.22, 0.50, 0.01,
            help=(
                "Lower clamp for CH2 illumination compensation when enabled "
                "(safe range 0.22-0.50; default 0.50)."
            ),
        ),
        ConfigFieldSpec(
            "parasite_bg_sigma", "float", 25.0, "target_detection", "CH2",
            "Background sigma", 1.0, 120.0, 1.0,
        ),
        ConfigFieldSpec(
            "parasite_core_snr", "float", 7.5, "target_detection", "CH2",
            "Core SNR", 1.0, 30.0, 0.1,
        ),
        ConfigFieldSpec(
            "parasite_core_min_intensity", "float", 22.0, "target_detection", "CH2",
            "Core minimum intensity", 0.0, 120.0, 1.0,
        ),
        ConfigFieldSpec(
            "parasite_tail_snr", "float", 2.6, "target_detection", "CH2",
            "Tail SNR", 0.5, 20.0, 0.1,
        ),
        ConfigFieldSpec(
            "parasite_tail_min_intensity", "float", 6.0, "target_detection", "CH2",
            "Tail minimum intensity", 0.0, 80.0, 1.0,
        ),
        ConfigFieldSpec(
            "parasite_min_peak_intensity", "float", 28.0, "target_detection", "CH2",
            "Minimum peak intensity", 0.0, 160.0, 1.0,
        ),
        ConfigFieldSpec(
            "parasite_min_area", "int", 10, "target_detection", "CH2",
            "Minimum core area (px)", 1, 500, 1,
        ),
        ConfigFieldSpec(
            "parasite_max_single_area", "int", 900, "target_detection", "CH2",
            "Maximum single area (px)", 20, 20000, 10,
        ),
        ConfigFieldSpec(
            "parasite_split_min_distance", "int", 7, "target_detection", "CH2",
            "Split peak distance", 2, 80, 1,
        ),
        ConfigFieldSpec(
            "parasite_split_smooth_sigma", "float", 1.2, "target_detection", "CH2",
            "Split smoothing sigma", 0.1, 8.0, 0.1,
        ),
        # CH2 flagellum classification (6 fields)
        ConfigFieldSpec(
            "flagellum_max_tail_length", "float", 24.0, "target_classification", "CH2",
            "Flagellum tail length", 1.0, 120.0, 0.5,
        ),
        ConfigFieldSpec(
            "flagellum_max_aspect_ratio", "float", 2.35, "target_classification", "CH2",
            "Flagellum aspect ratio", 1.0, 100.0, 0.05,
        ),
        ConfigFieldSpec(
            "flagellum_min_solidity", "float", 0.78, "target_classification", "CH2",
            "Flagellum minimum solidity", 0.0, 1.0, 0.01,
        ),
        ConfigFieldSpec(
            "flagellum_max_enclosing_fill", "float", 0.42, "target_classification", "CH2",
            "Flagellum enclosing fill", 0.05, 1.0, 0.01,
        ),
        ConfigFieldSpec(
            "flagellum_max_major_axis", "float", 36.0, "target_classification", "CH2",
            "Flagellum major axis", 1.0, 200.0, 0.5,
        ),
        ConfigFieldSpec(
            "flagellum_tail_area_ratio", "float", 3.5, "target_classification", "CH2",
            "Tail/core area ratio", 1.0, 100.0, 0.1,
        ),
        # Association (10 fields)
        ConfigFieldSpec(
            "max_cytoplasm_distance_px", "float", 95.0, "association", "ASSOC",
            "Max cytoplasm distance", 0.0, 300.0, 1.0,
        ),
        ConfigFieldSpec(
            "reference_nucleus_radius_px", "float", 40.0, "association", "ASSOC",
            "Reference nucleus radius", 5.0, 150.0, 1.0,
        ),
        ConfigFieldSpec(
            "cytoplasm_scale_min", "float", 0.25, "association", "ASSOC",
            "Cytoplasm scale min", 0.05, 2.0, 0.05,
        ),
        ConfigFieldSpec(
            "cytoplasm_scale_max", "float", 4.0, "association", "ASSOC",
            "Cytoplasm scale max", 1.0, 10.0, 0.1,
        ),
        ConfigFieldSpec(
            "border_reference_edge_px", "float", 80.0, "association", "ASSOC",
            "Border reference edge", 5.0, 300.0, 1.0,
        ),
        ConfigFieldSpec(
            "border_geometric_fallback_px", "float", 2.0, "association", "ASSOC",
            "Border fallback (px)", 0.0, 20.0, 0.5,
        ),
        ConfigFieldSpec(
            "require_near_nucleus_for_infection", "bool", True, "association", "ASSOC",
            "Require near nucleus",
        ),
        ConfigFieldSpec(
            "cluster_max_gap_px", "float", 8.0, "association", "ASSOC",
            "Cluster max gap (px)", 0.0, 100.0, 0.5,
        ),
        ConfigFieldSpec(
            "cluster_max_span_px", "float", 120.0, "association", "ASSOC",
            "Cluster max span (px)", 10.0, 1000.0, 5.0,
        ),
        ConfigFieldSpec(
            "cluster_tie_tolerance_px", "float", 5.0, "association", "ASSOC",
            "Cluster tie tolerance (px)", 0.0, 100.0, 0.5,
        ),
    ),
    groups=(
        ConfigGroupSpec("CH1", "Nuclei (CH1)", 0),
        ConfigGroupSpec("CH2", "Parasites & Flagella (CH2)", 1),
        ConfigGroupSpec("ASSOC", "Cell-Parasite Association", 2),
    ),
)

DEFAULT_CONFIG = ConfigValues.defaults(CONFIG_SCHEMA)
TCRUZI_STAGES = ("host_detection", "target_detection", "target_classification", "association")
