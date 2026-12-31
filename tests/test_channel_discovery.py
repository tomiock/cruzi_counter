"""Channel contract, alias discovery and session manifest migration tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from biocounter.composition.registry import discover_image_sets as registry_discover
from biocounter.core.api import ChannelSpec, ImageSet, InputError
from biocounter.core.models import LoadedField
from biocounter.profiles.tcruzi.data import TcruziKeyenceAdapter
from biocounter.profiles.tcruzi.detection.nuclei import TcruziHostDetector
from biocounter.profiles.tcruzi.detection.parasites import TcruziTargetDetector
from biocounter.profiles.tcruzi.io import (
    CHANNELS,
    ChannelDiscoveryDiagnostics,
    discover_image_sets,
    discover_image_sets_with_diagnostics,
    normalize_channel_alias,
    resolve_channel_id,
    validate_channel_specs,
)
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review.storage import (
    SESSION_VERSION,
    session_from_dict,
    session_to_dict,
)
from tests.test_review_session import _build_v4_session
from _config_helpers import make_config


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def _spec(
    channel_id: str,
    role: str,
    *,
    label: str | None = None,
    order: int = 0,
    aliases: tuple[str, ...] = ("X",),
    required: bool = True,
) -> ChannelSpec:
    return ChannelSpec(
        id=channel_id,
        label=label or channel_id,
        order=order,
        required=required,
        role=role,
        aliases=aliases,
    )


def test_channel_specs_and_profile_validation():
    assert [spec.id for spec in CHANNELS] == ["ch1", "ch2"]
    assert [spec.role for spec in CHANNELS] == ["host", "target"]
    assert all(spec.required for spec in CHANNELS)
    assert resolve_channel_id(CHANNELS, "host") == "ch1"
    assert resolve_channel_id(CHANNELS, "target") == "ch2"
    assert validate_channel_specs(CHANNELS) == CHANNELS
    assert TCRUZI_PROFILE.channels == CHANNELS

    host = _spec("ch1", "host", aliases=("CH1",))
    target = _spec("ch2", "target", order=1, aliases=("CH2",))

    with pytest.raises(ValueError, match="exactly one 'host' and one 'target'"):
        validate_channel_specs((host,))
    with pytest.raises(ValueError, match="Unsupported channel role"):
        validate_channel_specs(
            (
                _spec("ch1", "host", aliases=("CH1",)),
                _spec("ch2", "aux", order=1, aliases=("CH2",)),
            )
        )
    with pytest.raises(ValueError, match="overlapping normalized alias"):
        validate_channel_specs(
            (
                _spec("ch1", "host", aliases=("CH1", "Same")),
                _spec("ch2", "target", order=1, aliases=("same",)),
            )
        )
    with pytest.raises(ValueError, match="at least one alias"):
        validate_channel_specs(
            (
                _spec("ch1", "host", aliases=()),
                target,
            )
        )
    with pytest.raises(ValueError, match="Duplicate channel id"):
        validate_channel_specs(
            (
                _spec("ch1", "host", aliases=("CH1",)),
                _spec("ch1", "target", order=1, aliases=("CH2",)),
            )
        )
    with pytest.raises(ValueError, match="Duplicate channel order"):
        validate_channel_specs(
            (
                _spec("ch1", "host", order=0, aliases=("CH1",)),
                _spec("ch2", "target", order=0, aliases=("CH2",)),
            )
        )
    with pytest.raises(ValueError, match="exactly one 'host' and one 'target'"):
        replace(TCRUZI_PROFILE, channels=(host,))


def test_alias_normalization_handles_case_accents_and_delimiters():
    assert normalize_channel_alias("  M-Ch_err. y ") == "mcherry"
    assert normalize_channel_alias("Célula") == "celula"
    assert normalize_channel_alias("ROJO") == "rojo"
    assert normalize_channel_alias("TRITC") == "tritc"


def test_discovery_ignores_ch4_moves_contar_and_warns_extra_tokens(tmp_path: Path):
    folder = tmp_path / "MOI10" / "New"
    ch1 = _touch(folder / "4hpi_1_CH1.tif")
    ch2 = _touch(folder / "4hpi_1_CH2.tif")
    _touch(folder / "4hpi_1_CH4.tif")
    contar = _touch(folder / "4hpi_1_CH1_contar.tif")
    _touch(folder / "4hpi_1_CH3.tif")

    diag = ChannelDiscoveryDiagnostics()
    sets = discover_image_sets(tmp_path, diagnostics=diag)

    assert len(sets) == 1
    image_set = sets[0]
    assert image_set.channels == {"ch1": ch1, "ch2": ch2}
    assert image_set.reference_paths == {"contar": contar}
    assert not hasattr(image_set, "ch1_path")
    assert not hasattr(image_set, "ch2_path")
    assert not hasattr(image_set, "ch4_path")
    assert not hasattr(ImageSet, "ch1_path")
    assert diag.errors == []
    assert any("CH3" in warning and "Ignored extra" in warning for warning in diag.warnings)

    registry_diag = ChannelDiscoveryDiagnostics()
    registry_sets = registry_discover(
        tmp_path, profile_id="tcruzi", diagnostics=registry_diag
    )
    assert registry_sets == sets
    assert registry_diag.warnings == diag.warnings


def test_discovery_alias_overrides_are_dataset_local(tmp_path: Path):
    folder = tmp_path / "run"
    ch1 = _touch(folder / "4hpi_1_DAPI.tif")
    ch2 = _touch(folder / "4hpi_1_TRITC.tif")
    _touch(folder / "4hpi_1_red.tif")

    sets, diag = discover_image_sets_with_diagnostics(
        tmp_path,
        host_aliases=("DAPI",),
        target_aliases=("TRITC",),
    )

    assert len(sets) == 1
    assert sets[0].channels == {"ch1": ch1, "ch2": ch2}
    assert any("red" in warning for warning in diag.warnings)


def test_discovery_reports_duplicate_and_missing_required_channels(tmp_path: Path):
    duplicate_dir = tmp_path / "dup"
    _touch(duplicate_dir / "01_CH1.tif")
    _touch(duplicate_dir / "01_Nuclei.tif")
    _touch(duplicate_dir / "01_CH2.tif")

    missing_dir = tmp_path / "missing"
    _touch(missing_dir / "02_CH1.tif")
    _touch(missing_dir / "02_CH1_contar.tif")
    _touch(missing_dir / "02_CH3.tif")

    sets, diag = discover_image_sets_with_diagnostics(
        tmp_path,
        host_aliases=("CH1", "Nuclei"),
        target_aliases=("CH2",),
    )

    assert sets == []
    assert any("Duplicate candidates" in error for error in diag.errors)
    assert any("Incomplete group" in warning for warning in diag.warnings)
    assert any("Ignored extra/unknown channel-like token" in warning for warning in diag.warnings)


def test_session_manifest_roundtrip_and_v4_v5_migration():
    base, _, _, _ = _build_v4_session()
    manifest = (
        ChannelSpec(
            id="ch1",
            label="Nuclei",
            order=0,
            required=True,
            role="host",
            aliases=("CH1", "DAPI"),
            fluorophore="FITC",
            color=(10, 20, 30),
            emission_nm=520,
            excitation_nm=490,
        ),
        ChannelSpec(
            id="ch2",
            label="Parasites",
            order=1,
            required=True,
            role="target",
            aliases=("CH2", "TRITC"),
            fluorophore="TRITC",
            color=None,
            emission_nm=580,
            excitation_nm=550,
        ),
    )
    session = replace(base, channels=manifest)
    raw = session_to_dict(session, TCRUZI_PROFILE)

    assert raw["version"] == SESSION_VERSION == 6
    assert [entry["id"] for entry in raw["channels"]] == ["ch1", "ch2"]
    assert raw["channels"][0]["color"] == [10, 20, 30]
    assert raw["channels"][1]["color"] is None
    assert raw["channels"][0]["emission_nm"] == 520
    loaded = session_from_dict(raw, TCRUZI_PROFILE)
    assert loaded.channels == manifest
    assert loaded.channel_manifest == manifest
    assert session_to_dict(loaded, TCRUZI_PROFILE)["channels"] == raw["channels"]

    # v4: no top-level manifest, flat image_set paths, no excluded key.
    v4 = {key: value for key, value in raw.items() if key != "channels"}
    v4["version"] = 4
    result = v4["results"][0]
    result.pop("excluded", None)
    image_set = result["result"]["image_set"]
    image_set.clear()
    image_set.update(
        {
            "sample_id": "legacy/field",
            "metadata": {"condition": "legacy", "field_number": 1},
            "ch1_path": "legacy_CH1.tif",
            "ch2_path": "legacy_CH2.tif",
            "ch4_path": "legacy_CH4.tif",
            "contar_path": "legacy_contar.json",
        }
    )
    loaded_v4 = session_from_dict(v4, TCRUZI_PROFILE)
    assert loaded_v4.channels == TCRUZI_PROFILE.channels
    migrated_v4 = loaded_v4.results[0].result.image_set
    assert migrated_v4.channels == {
        "ch1": Path("legacy_CH1.tif"),
        "ch2": Path("legacy_CH2.tif"),
    }
    assert migrated_v4.reference_paths == {"contar": Path("legacy_contar.json")}
    assert loaded_v4.results[0].excluded is False
    assert session_to_dict(loaded_v4, TCRUZI_PROFILE)["version"] == 6

    # v5: keeps excluded; channels.contar/ch4 in old channel map migrate.
    v5 = {key: value for key, value in raw.items() if key != "channels"}
    v5["version"] = 5
    v5["results"][0]["excluded"] = True
    image_set = v5["results"][0]["result"]["image_set"]
    image_set["channels"] = {
        "ch1": "field_CH1.tif",
        "ch2": "field_CH2.tif",
        "ch4": "field_CH4.tif",
        "contar": "field_contar.json",
    }
    image_set.pop("reference_paths", None)
    loaded_v5 = session_from_dict(v5, TCRUZI_PROFILE)
    assert loaded_v5.channels == TCRUZI_PROFILE.channels
    assert loaded_v5.results[0].excluded is True
    migrated_v5 = loaded_v5.results[0].result.image_set
    assert migrated_v5.channels == {
        "ch1": Path("field_CH1.tif"),
        "ch2": Path("field_CH2.tif"),
    }
    assert migrated_v5.reference_paths == {"contar": Path("field_contar.json")}


def test_discovery_accepts_attached_contar_suffix(tmp_path: Path):
    folder = tmp_path / "MOI10" / "New"
    ch1 = _touch(folder / "4hpi_1_CH1.tif")
    ch2 = _touch(folder / "4hpi_1_CH2.tif")
    contar = _touch(folder / "4hpi_1_CH1contar.tif")

    sets, diag = discover_image_sets_with_diagnostics(tmp_path)

    assert len(sets) == 1
    assert sets[0].channels == {"ch1": ch1, "ch2": ch2}
    assert sets[0].reference_paths == {"contar": contar}
    assert diag.errors == []


def test_detectors_require_exact_role_channel_ids():
    config = make_config()
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    host_field = LoadedField(
        image_set=ImageSet(sample_id="wrong", channels={}, metadata={}),
        channels={"ch2": image},
    )
    with pytest.raises(InputError, match="host channel"):
        TcruziHostDetector().detect(host_field, config)

    target_field = LoadedField(
        image_set=ImageSet(sample_id="wrong", channels={}, metadata={}),
        channels={"ch1": image},
    )
    with pytest.raises(InputError, match="target channel"):
        TcruziTargetDetector().detect(target_field, None, config)


def test_keyence_data_adapter_uses_profile_channel_aliases(tmp_path: Path):
    folder = tmp_path / "MOI10" / "New"
    host_path = _touch(folder / "4hpi_1_R.tif")
    target_path = _touch(folder / "4hpi_1_G.tif")
    profile = replace(
        TCRUZI_PROFILE,
        channels=(
            _spec("ch1", "host", order=0, aliases=("R",)),
            _spec("ch2", "target", order=1, aliases=("G",)),
        ),
    )

    draft = TcruziKeyenceAdapter().build_draft(tmp_path, profile=profile)

    assert len(draft.fields) == 1
    images = draft.fields[0].images
    assert {image.channel: Path(image.source) for image in images} == {
        "ch1": host_path,
        "ch2": target_path,
    }
    assert {image.destination for image in images} == {"CH1.tif", "CH2.tif"}


def test_session_manifest_validation_rejects_malformed_entries():
    base, _, _, _ = _build_v4_session()
    raw = session_to_dict(base, TCRUZI_PROFILE)

    bad_required = {**raw, "channels": [dict(raw["channels"][0]), dict(raw["channels"][1])]}
    bad_required["channels"][0]["required"] = "yes"
    with pytest.raises(ValueError, match="'required' must be a boolean"):
        session_from_dict(bad_required, TCRUZI_PROFILE)

    duplicate_id = {**raw, "channels": [dict(raw["channels"][0]), dict(raw["channels"][1])]}
    duplicate_id["channels"][1]["id"] = "ch1"
    with pytest.raises(ValueError, match="duplicate channel id"):
        session_from_dict(duplicate_id, TCRUZI_PROFILE)

    bad_color = {**raw, "channels": [dict(raw["channels"][0]), dict(raw["channels"][1])]}
    bad_color["channels"][0]["color"] = [1, 2]
    with pytest.raises(ValueError, match="'color' must be null or"):
        session_from_dict(bad_color, TCRUZI_PROFILE)
