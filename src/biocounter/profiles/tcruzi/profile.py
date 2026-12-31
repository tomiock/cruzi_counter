"""Immutable T. cruzi profile descriptor implementing the generic core contract."""

from __future__ import annotations

from dataclasses import dataclass

from ...core.api import (
    ChannelSpec,
    ClassSpec,
    ConfigSchema,
    CountSpec,
    DiagnosticSpec,
    EvaluationSpec,
    MetadataFieldSpec,
    StageSpec,
    Strategies,
)
from .association import ASSOCIATOR, COUNT_POLICY
from .config import CONFIG_SCHEMA
from .detection.nuclei import HOST_DETECTOR
from .detection.parasites import TARGET_CLASSIFIER, TARGET_DETECTOR
from .evaluation import TCRUZI_EVALUATION_SPEC
from .excel import TCRUZI_EXCEL_SPEC
from .io import CHANNELS, METADATA_FIELDS
from .legacy import LEGACY_ADAPTER
from .review import TCRUZI_REVIEW_POLICY
from .ui import UI_METADATA

CLASSES: tuple[ClassSpec, ...] = (
    ClassSpec(
        "amastigote",
        "Amastigote",
        "Amastigote",
        assignable_to_host=True,
        allow_unassign=True,
        counted=True,
    ),
)

COUNTS: tuple[CountSpec, ...] = (
    CountSpec("n_cells_total", "Cells", number_format="0"),
    CountSpec("n_cells_uninfected", "Uninfected", number_format="0"),
    CountSpec("n_cells_1_ama", "1 ama", number_format="0"),
    CountSpec("n_cells_2plus_ama", "2+ amas", number_format="0"),
    CountSpec("n_cells_infected", "Infected", number_format="0"),
    CountSpec("pct_infected", "% infected", kind="ratio", decimals=2, number_format="0.00"),
    CountSpec("n_amas", "Amastigotes", number_format="0"),
    CountSpec("n_tripos", "Trypomastigotes", number_format="0"),
    CountSpec("n_extracellular", "Extracellular", number_format="0"),
    CountSpec("n_total_parasites", "Total parasites", number_format="0"),
    CountSpec(
        "amas_per_infected_cell",
        "Amas / infected cell",
        kind="average",
        decimals=2,
        number_format="0.00",
    ),
)

DIAGNOSTIC_SPECS: tuple[DiagnosticSpec, ...] = (
    DiagnosticSpec("sigma_noise", "Sigma noise", "host_detection"),
    DiagnosticSpec("threshold", "Threshold", "host_detection"),
    DiagnosticSpec("n_binary_cc", "Binary components", "host_detection"),
    DiagnosticSpec("n_peaks", "Peaks", "host_detection"),
    DiagnosticSpec("n_candidates", "Candidates", "host_detection"),
    DiagnosticSpec("n_border_owned", "Border owned", "host_detection"),
    DiagnosticSpec("core_threshold", "Core threshold", "target_detection"),
    DiagnosticSpec("tail_threshold", "Tail threshold", "target_detection"),
    DiagnosticSpec("n_core_cc", "Core components", "target_detection"),
    DiagnosticSpec("n_multicore_components", "Multicore components", "target_detection"),
    DiagnosticSpec("n_collapse", "Collapsed clusters", "target_detection"),
    DiagnosticSpec("n_assigned", "Assigned", "association"),
    DiagnosticSpec("n_out_of_range", "Out of range", "association"),
    DiagnosticSpec("n_trypos", "Trypomastigotes", "association"),
    DiagnosticSpec("n_clusters", "Clusters", "association"),
    DiagnosticSpec("n_cluster_members", "Cluster members", "association"),
    DiagnosticSpec("n_orphan_clusters", "Orphan clusters", "association"),
    DiagnosticSpec("n_tied_clusters", "Tied clusters", "association"),
    DiagnosticSpec("n_split_clusters", "Split clusters", "association"),
    DiagnosticSpec("n_exact_ties", "Exact tie warnings", "association"),
    DiagnosticSpec("r_mem_px", "Reference margin (px)", "association", "{:.4f}"),
    DiagnosticSpec("border_eval_state", "Border state", "association"),
    DiagnosticSpec("border_warning", "Border warning", "association"),
)

STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        "host_detection",
        "Host detection",
        "host_detector",
        input_channels=("ch1",),
        order=0,
    ),
    StageSpec(
        "target_detection",
        "Target detection",
        "target_detector",
        input_channels=("ch2",),
        order=1,
    ),
    StageSpec(
        "target_classification",
        "Target classification",
        "target_classifier",
        depends_on=("target_detection",),
        input_channels=("ch2",),
        order=2,
    ),
    StageSpec(
        "association",
        "Association",
        "associator",
        depends_on=("host_detection", "target_classification"),
        order=3,
    ),
)

STRATEGIES = Strategies(
    host_detector=HOST_DETECTOR,
    target_detector=TARGET_DETECTOR,
    target_classifier=TARGET_CLASSIFIER,
    associator=ASSOCIATOR,
    count_policy=COUNT_POLICY,
)


@dataclass(frozen=True)
class TcruziProfile:
    """Static descriptor for the T. cruzi assay profile."""

    profile_id: str = "tcruzi"
    profile_version: int = 1
    config_schema: ConfigSchema = CONFIG_SCHEMA
    metadata_fields: tuple[MetadataFieldSpec, ...] = METADATA_FIELDS
    channels: tuple[ChannelSpec, ...] = CHANNELS
    classes: tuple[ClassSpec, ...] = CLASSES
    counts: tuple[CountSpec, ...] = COUNTS
    diagnostics: tuple[DiagnosticSpec, ...] = DIAGNOSTIC_SPECS
    stages: tuple[StageSpec, ...] = STAGES
    strategies: Strategies = STRATEGIES
    evaluation: EvaluationSpec = TCRUZI_EVALUATION_SPEC
    review_policy: object = TCRUZI_REVIEW_POLICY
    excel_spec: object = TCRUZI_EXCEL_SPEC
    ui: object = UI_METADATA
    legacy_sessions: tuple[object, ...] = (LEGACY_ADAPTER,)

    def normalize_target_payload(self, target: object) -> object:
        if not isinstance(target, dict):
            return target
        normalized = dict(target)
        if "flagellated" in normalized and not isinstance(
            normalized["flagellated"], bool
        ):
            raise ValueError("Target 'flagellated' must be a boolean")
        kind_key = "kind" if "kind" in normalized else "class_id"
        kind = normalized.get(kind_key)
        if kind == "trypomastigote":
            normalized[kind_key] = "amastigote"
            normalized["flagellated"] = True
        elif kind == "extracellular":
            normalized[kind_key] = "amastigote"
            normalized["flagellated"] = False
        if normalized.get("flagellated") is True:
            for owner_key in ("assigned_cell_id", "host_id"):
                if owner_key in normalized:
                    normalized[owner_key] = None
        return normalized

    def normalize_result_payload(self, payload: object) -> object:
        if not isinstance(payload, dict):
            return payload
        image_set = payload.get("image_set")
        if not isinstance(image_set, dict):
            return payload
        channels = image_set.get("channels")
        if not isinstance(channels, dict) or not any(
            str(key).casefold() == "ch4" for key in channels
        ):
            return payload
        normalized = dict(payload)
        normalized_image_set = dict(image_set)
        normalized_image_set["channels"] = {
            key: value
            for key, value in channels.items()
            if str(key).casefold() != "ch4"
        }
        normalized["image_set"] = normalized_image_set
        return normalized


TCRUZI_PROFILE = TcruziProfile()
