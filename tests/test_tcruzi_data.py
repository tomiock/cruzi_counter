"""Unit tests for T. cruzi evaluation spec, data adapters and legacy codec."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from biocounter.composition import registry
from biocounter.core.data import (
    build_dataset,
    migrate_v1_to_v2,
    open_dataset,
    sha256_file,
    validate_dataset,
)
from biocounter.core.errors import DatasetError
from biocounter.profiles.tcruzi.data import (
    TcruziAnaAdapter,
    TcruziKeyenceAdapter,
    TcruziLegacyCodec,
)
from biocounter.profiles.tcruzi.evaluation import TCRUZI_EVALUATION_SPEC
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE


def test_registry_exposes_tcruzi_data_adapters_and_codec() -> None:
    adapters = registry.get_data_adapters("tcruzi")
    assert len(adapters) == 2
    codec = registry.get_legacy_codec("tcruzi")
    assert codec.codec_id == "tcruzi_legacy_v1"
    assert TCRUZI_PROFILE.evaluation is TCRUZI_EVALUATION_SPEC
    assert len(TCRUZI_EVALUATION_SPEC.legacy_gt_keys) == 8


def test_tcruzi_evaluation_group_resolvers() -> None:
    resolvers = {spec.key: spec.resolver for spec in TCRUZI_EVALUATION_SPEC.groups}
    meta = {
        "sample_id": "MOI10/New/4hpi_1",
        "condition": "MOI10-New-4hpi",
        "timepoint": "4hpi",
    }
    assert resolvers["condition"](meta) == "MOI10-New-4hpi"
    assert resolvers["timepoint"](meta) == "4hpi"
    assert resolvers["moi"](meta) == "MOI10"
    assert resolvers["population"](meta) == "New"

    fallback = {"sample_id": "MOI20/Old/24hpi_3"}
    assert resolvers["timepoint"](fallback) == "24hpi"
    assert resolvers["moi"](fallback) == "MOI20"
    assert resolvers["population"](fallback) == "Old"


def test_tcruzi_keyence_adapter_builds_valid_v2_dataset(tmp_path: Path) -> None:
    src = tmp_path / "repo"
    proc = src / "data" / "processed" / "MOI10" / "New"
    proc.mkdir(parents=True)
    (proc / "4hpi_1_CH1.tif").write_bytes(b"ch1-bytes")
    (proc / "4hpi_1_CH2.tif").write_bytes(b"ch2-bytes")
    (proc / "4hpi_2_CH1.tif").write_bytes(b"ch1-no-gt")
    (proc / "4hpi_2_CH2.tif").write_bytes(b"ch2-no-gt")

    gt_dir = src / "tests"
    gt_dir.mkdir(parents=True)
    (gt_dir / "gt_counts.json").write_text(
        json.dumps(
            {
                "MOI10/New/4hpi_1": {
                    "cells": 42,
                    "amas": 11,
                    "tripos": 2,
                    "infected_cells": 10,
                    "cells_1_ama": 9,
                    "cells_2plus_ama": 1,
                }
            }
        ),
        encoding="utf-8",
    )

    adapter = TcruziKeyenceAdapter()
    assert adapter.can_handle(src) is True

    out_root = tmp_path / "standardized"
    summary = build_dataset(
        out_root,
        profile=TCRUZI_PROFILE,
        adapters=(adapter,),
        source=src,
    )
    assert summary.ok is True
    report = validate_dataset(out_root, profile=TCRUZI_PROFILE)
    assert report.ok is True

    ds = open_dataset(out_root, profile=TCRUZI_PROFILE)
    fields = list(ds.iter_fields())
    assert len(fields) == 2
    sol = ds.load_solution("MOI10/New/4hpi_1")
    assert sol.gt_quality == "exact"
    assert sol.counts["n_cells_total"] == 42
    assert sol.counts["n_amas"] == 11
    assert sol.counts["n_tripos"] == 2
    assert sol.counts["n_cells_infected"] == 10
    assert sol.counts["n_cells_uninfected"] is None
    assert sol.counts["n_total_parasites"] is None
    assert {img.channel for img in sol.images} == {"ch1", "ch2"}


def test_tcruzi_ana_adapter_tiers_and_exceptions(tmp_path: Path) -> None:
    ref = tmp_path / "conteos_ana"
    img_exact = ref / "images" / "EXP1" / "MOI10" / "N1" / "24hpi" / "N1-original.jpg"
    img_approx = ref / "images" / "EXP1" / "MOI10" / "N1" / "24hpi" / "N2-original.jpg"
    img_ann_a = ref / "images" / "EXP3" / "Tc-CLBr-LS" / "N1" / "A1-annotated.jpg"
    img_ann_b = ref / "images" / "EXP3" / "Tc-SN3-LNG" / "N1" / "A1-annotated.jpg"
    for p, content in (
        (img_exact, b"exact-jpg"),
        (img_approx, b"approx-jpg"),
        (img_ann_a, b"shared-ann"),
        (img_ann_b, b"shared-ann"),
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)

    fields_payload = {
        "fields": {
            "EXP1/MOI10/N1/24hpi/N1": {
                "experiment": "EXP1",
                "condition": "MOI10",
                "timepoint": "24hpi",
                "field": "N1",
                "cells": 10,
                "infected_cells": 2,
                "uninfected_cells": 8,
                "cells_1_ama": 1,
                "cells_2plus_ama": 1,
                "amas": 3,
                "tripos": 0,
                "total_parasites": 3,
                "amas_quality": "reported",
                "exact_for_benchmark": True,
                "benchmark_exclusion_reasons": [],
                "images": [{"path": "images/EXP1/MOI10/N1/24hpi/N1-original.jpg", "role": "original"}],
            },
            "EXP1/MOI10/N1/24hpi/N2": {
                "experiment": "EXP1",
                "condition": "MOI10",
                "timepoint": "24hpi",
                "field": "N2",
                "cells": 12,
                "infected_cells": 3,
                "uninfected_cells": 9,
                "cells_1_ama": 1,
                "cells_2plus_ama": 2,
                "amas": 5,
                "tripos": 0,
                "total_parasites": 5,
                "amas_quality": "approximate",
                "exact_for_benchmark": False,
                "benchmark_exclusion_reasons": ["amas_approximate"],
                "images": [{"path": "images/EXP1/MOI10/N1/24hpi/N2-original.jpg", "role": "original"}],
            },
            "EXP3/Tc-CLBr-LS/N1/A1-MOI2": {
                "experiment": "EXP3",
                "condition": "Tc CLBr-LS",
                "timepoint": None,
                "field": "A1",
                "cells": 20,
                "infected_cells": 1,
                "uninfected_cells": 19,
                "cells_1_ama": 1,
                "cells_2plus_ama": 0,
                "amas": 1,
                "tripos": None,
                "total_parasites": 1,
                "amas_quality": "reported",
                "exact_for_benchmark": False,
                "benchmark_exclusion_reasons": ["tripos_not_measured", "missing_tripos"],
                "per_cell_amastigotes": [{"cell": 1, "amastigotes": 1}],
                "images": [{"path": "images/EXP3/Tc-CLBr-LS/N1/A1-annotated.jpg", "role": "annotated"}],
            },
            "EXP3/Tc-SN3-LNG/N1/A1-MOI2": {
                "experiment": "EXP3",
                "condition": "Tc SN3-LNG",
                "timepoint": None,
                "field": "A1",
                "cells": 20,
                "infected_cells": 1,
                "uninfected_cells": 19,
                "cells_1_ama": 1,
                "cells_2plus_ama": 0,
                "amas": 1,
                "tripos": None,
                "total_parasites": 1,
                "amas_quality": "reported",
                "exact_for_benchmark": False,
                "benchmark_exclusion_reasons": ["tripos_not_measured", "missing_tripos"],
                "images": [{"path": "images/EXP3/Tc-SN3-LNG/N1/A1-annotated.jpg", "role": "annotated"}],
            },
        }
    }
    (ref / "fields.json").write_text(json.dumps(fields_payload), encoding="utf-8")

    adapter = TcruziAnaAdapter()
    assert adapter.can_handle(ref) is True
    out_root = tmp_path / "standardized"
    summary = build_dataset(out_root, profile=TCRUZI_PROFILE, adapters=(adapter,), source=ref)
    assert summary.ok is True
    assert validate_dataset(out_root, profile=TCRUZI_PROFILE).ok is True

    ds = open_dataset(out_root, profile=TCRUZI_PROFILE)
    assert ds.load_solution("ana_exp1/MOI10/N1/24hpi/N1").gt_quality == "exact"
    assert ds.load_solution("ana_exp1/MOI10/N1/24hpi/N2").gt_quality == "approximate"
    exp3 = ds.load_solution("ana_exp3/Tc-CLBr-LS/N1/A1-MOI2")
    assert exp3.gt_quality == "excluded"
    assert "annotated_only" in exp3.quality_reasons
    assert exp3.profile_data["per_cell_amastigotes"] == [{"cell": 1, "amastigotes": 1}]


def test_tcruzi_legacy_codec_migrates_mixed_v1_tree(tmp_path: Path) -> None:
    root = tmp_path / "v1"
    k_img1 = root / "images" / "keyence_moi" / "MOI10" / "New" / "4hpi" / "4hpi_1" / "CH1.tif"
    k_img2 = root / "images" / "keyence_moi" / "MOI10" / "New" / "4hpi" / "4hpi_1" / "CH2.tif"
    a_img = root / "images" / "ana_exp3" / "Tc-CLBr-LS" / "N1" / "A1-MOI2" / "source.jpg"
    for p, content in ((k_img1, b"k1"), (k_img2, b"k2"), (a_img, b"a1")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    k_sha = sha256_file(k_img1)

    k_sol = root / "solutions" / "keyence_moi" / "MOI10" / "New" / "4hpi" / "4hpi_1.json"
    k_sol.parent.mkdir(parents=True, exist_ok=True)
    k_sol.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment": "keyence_moi",
                "group": "MOI10/New/4hpi",
                "image_id": "4hpi_1",
                "sample_id": "MOI10/New/4hpi_1",
                "counts": {
                    "cells": 42,
                    "infected_cells": 10,
                    "uninfected_cells": None,
                    "cells_1_ama": 9,
                    "cells_2plus_ama": 1,
                    "amas": 11,
                    "tripos": 2,
                    "total_parasites": None,
                },
                "amas_quality": "unknown",
                "exact_for_benchmark": True,
                "warnings": [],
                "benchmark_exclusion_reasons": [],
                "image": {"files": ["CH1.tif", "CH2.tif"], "channels": ["CH1", "CH2"]},
            }
        ),
        encoding="utf-8",
    )

    a_sol = root / "solutions" / "ana_exp3" / "Tc-CLBr-LS" / "N1" / "A1-MOI2.json"
    a_sol.parent.mkdir(parents=True, exist_ok=True)
    a_sol.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment": "ana_exp3",
                "group": "Tc-CLBr-LS/N1",
                "image_id": "A1-MOI2",
                "sample_id": "ana_exp3/Tc-CLBr-LS/N1/A1-MOI2",
                "counts": {
                    "cells": 10,
                    "infected_cells": 1,
                    "uninfected_cells": 9,
                    "cells_1_ama": 1,
                    "cells_2plus_ama": 0,
                    "amas": 1,
                    "tripos": None,
                    "total_parasites": 1,
                },
                "amas_quality": "reported",
                "exact_for_benchmark": False,
                "warnings": [],
                "benchmark_exclusion_reasons": ["tripos_not_measured"],
                "image": {
                    "file": "source.jpg",
                    "source_role": "annotated_only",
                    "exception": "annotated_images_allowed_when_no_raw_source",
                },
            }
        ),
        encoding="utf-8",
    )

    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "layout": "standardized-v1",
                "experiments": {
                    "keyence_moi": {"groups": ["MOI10/New/4hpi"]},
                    "ana_exp3": {"groups": ["Tc-CLBr-LS/N1"]},
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="legacy codec"):
        open_dataset(root, profile=TCRUZI_PROFILE)

    codec = TcruziLegacyCodec()
    migrated = migrate_v1_to_v2(root, profile=TCRUZI_PROFILE, legacy_codec=codec)
    assert migrated.ok is True
    assert sha256_file(k_img1) == k_sha
    assert validate_dataset(root, profile=TCRUZI_PROFILE).ok is True

    ds = open_dataset(root, profile=TCRUZI_PROFILE)
    assert ds.load_solution("MOI10/New/4hpi_1").gt_quality == "exact"
    assert ds.load_solution("ana_exp3/Tc-CLBr-LS/N1/A1-MOI2").gt_quality == "excluded"
