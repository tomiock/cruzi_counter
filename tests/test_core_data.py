"""Generic unit tests for ``biocounter.core.data`` (no profile imports)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import pytest

from biocounter.core.contracts import (
    ChannelSpec,
    CountSpec,
    EvaluationCountSpec,
    EvaluationSpec,
    MetadataFieldSpec,
)
from biocounter.core.data import (
    LAYOUT_NAME,
    SCHEMA_VERSION,
    DatasetDraft,
    DatasetException,
    DatasetManifest,
    FieldDraft,
    FileIntegrity,
    ImageFileSpec,
    SolutionDraft,
    SolutionRecord,
    SourceImage,
    build_dataset,
    collect_inventory,
    migrate_v1_to_v2,
    open_dataset,
    sha256_file,
    validate_dataset,
)
from biocounter.core.errors import DatasetError


@dataclass(frozen=True)
class FakeProfile:
    profile_id: str = "fake"
    metadata_fields: tuple[MetadataFieldSpec, ...] = (
        MetadataFieldSpec("condition", "Condition", "str", 0),
        MetadataFieldSpec("field_number", "Field number", "int", 1),
    )
    channels: tuple[ChannelSpec, ...] = (
        ChannelSpec("ch_a", "Channel A", 0, True),
        ChannelSpec("ch_b", "Channel B", 1, False),
    )
    counts: tuple[CountSpec, ...] = (
        CountSpec("n_items", "Items"),
        CountSpec("n_secondary", "Secondary"),
    )
    evaluation: EvaluationSpec = EvaluationSpec(
        counts=(
            EvaluationCountSpec("n_items", "items", "Items"),
        ),
        legacy_gt_keys={"items": "n_items", "secondary": "n_secondary"},
    )


FAKE_PROFILE = FakeProfile()


class FakeAdapter:
    adapter_id = "fake_adapter"

    def __init__(self, draft: DatasetDraft | None = None, *, handle: bool = True) -> None:
        self._draft = draft
        self._handle = handle

    def can_handle(self, source: Path | None) -> bool:
        return self._handle

    def build_draft(self, source: Path | None, *, profile: Any) -> DatasetDraft:
        assert self._draft is not None
        return self._draft


class FakeLegacyCodec:
    codec_id = "fake_legacy_v1"

    def can_handle(self, raw: Mapping[str, Any], *, path: Path) -> bool:
        return isinstance(raw, Mapping) and raw.get("schema_version") == 1

    def upgrade_v1_solution(
        self, raw: Mapping[str, Any], *, path: Path
    ) -> SolutionRecord:
        dataset_root = next(p.parent for p in path.parents if p.name == "solutions")
        experiment = str(raw["experiment"])
        group = str(raw["group"])
        image_id = str(raw["image_id"])
        img_path = dataset_root / "images" / experiment / group / image_id / str(raw["image"]["file"])
        return SolutionRecord(
            profile="fake",
            experiment=experiment,
            group=group,
            image_id=image_id,
            sample_id=str(raw["sample_id"]),
            metadata={"condition": "cond_a", "field_number": 1},
            counts={
                "n_items": raw["counts"].get("items"),
                "n_secondary": raw["counts"].get("secondary"),
            },
            gt_quality="exact",
            images=(
                ImageFileSpec(
                    file=str(raw["image"]["file"]),
                    role="raw_channel",
                    channel="ch_a",
                    size=int(img_path.stat().st_size),
                    sha256=sha256_file(img_path),
                ),
            ),
            provenance={"codec": self.codec_id},
        )

    def upgrade_v1_manifest(
        self, raw: Mapping[str, Any], *, root: Path
    ) -> DatasetManifest:
        inventory = collect_inventory(root)
        return DatasetManifest(
            schema_version=SCHEMA_VERSION,
            layout=LAYOUT_NAME,
            profile="fake",
            experiments=dict(raw.get("experiments", {})),
            totals={"experiments": 1, "groups": 1, "images": 1, "image_files": 1, "solutions": 1},
            inventory=inventory,
            exceptions=(),
            provenance={"codec": self.codec_id},
        )


def _make_source_image(path: Path, data: bytes = b"fake-image-bytes") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _make_fake_draft(
    src_img: Path,
    *,
    experiment: str = "exp_one",
    group: str = "grp_a",
    image_id: str = "f1",
    sample_id: str | None = None,
    counts: dict[str, int | None] | None = None,
    gt_quality: str = "exact",
    quality_reasons: tuple[str, ...] = (),
    role: str = "raw_channel",
    channel: str | None = "ch_a",
    exceptions: tuple[DatasetException, ...] = (),
) -> DatasetDraft:
    sid = sample_id or f"{experiment}/{group}/{image_id}"
    return DatasetDraft(
        experiment=experiment,
        groups=(group,),
        fields=(
            FieldDraft(
                experiment=experiment,
                group=group,
                image_id=image_id,
                sample_id=sid,
                metadata={"condition": "cond_a", "field_number": 1},
                images=(
                    SourceImage(
                        source=src_img,
                        destination="ch_a.bin",
                        role=role,
                        channel=channel,
                    ),
                ),
                solution=SolutionDraft(
                    counts=counts if counts is not None else {"n_items": 5, "n_secondary": 2},
                    gt_quality=gt_quality,  # type: ignore[arg-type]
                    quality_reasons=quality_reasons,
                    provenance={"adapter": "fake_adapter"},
                ),
            ),
        ),
        exceptions=exceptions,
        sources=({"id": "src_img", "path": str(src_img), "adapter": "fake_adapter"},),
    )


def _make_v1_dataset(root: Path) -> Path:
    img_path = root / "images" / "exp_one" / "grp_a" / "f1" / "ch_a.bin"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(b"v1-raw-bytes")

    sol_path = root / "solutions" / "exp_one" / "grp_a" / "f1.json"
    sol_path.parent.mkdir(parents=True, exist_ok=True)
    sol_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment": "exp_one",
                "group": "grp_a",
                "image_id": "f1",
                "sample_id": "exp_one/grp_a/f1",
                "counts": {"items": 7, "secondary": 3},
                "image": {"file": "ch_a.bin"},
            }
        ),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "layout": "standardized-v1",
        "experiments": {"exp_one": {"groups": ["grp_a"]}},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_build_open_and_validate_v2_roundtrip(tmp_path: Path) -> None:
    src_img = _make_source_image(tmp_path / "src" / "a.bin")
    dataset_root = tmp_path / "standardized"
    adapter = FakeAdapter(_make_fake_draft(src_img))

    summary = build_dataset(dataset_root, profile=FAKE_PROFILE, adapters=(adapter,))
    assert summary.ok is True
    assert summary.dry_run is False
    assert "manifest.json" in summary.written
    assert src_img.is_file()

    report = validate_dataset(dataset_root, profile=FAKE_PROFILE)
    assert report.ok is True
    assert report.errors == ()

    ds = open_dataset(dataset_root, profile=FAKE_PROFILE)
    assert ds.manifest.schema_version == 2
    fields = list(ds.iter_fields())
    assert len(fields) == 1
    assert fields[0].sample_id == "exp_one/grp_a/f1"
    sol = ds.load_solution("exp_one/grp_a/f1")
    assert sol.counts == {"n_items": 5, "n_secondary": 2}

    # Subroot under images/ resolves the same dataset root.
    sub_ds = open_dataset(dataset_root / "images" / "exp_one", profile=FAKE_PROFILE)
    assert len(list(sub_ds.iter_fields())) == 1


def test_build_idempotent_dry_run_and_non_destructive(tmp_path: Path) -> None:
    src_img = _make_source_image(tmp_path / "src" / "a.bin", b"stable-bytes")
    dataset_root = tmp_path / "standardized"
    adapter = FakeAdapter(_make_fake_draft(src_img))

    dry = build_dataset(dataset_root, profile=FAKE_PROFILE, adapters=(adapter,), dry_run=True)
    assert dry.dry_run is True
    assert not dataset_root.exists()
    assert src_img.read_bytes() == b"stable-bytes"

    first = build_dataset(dataset_root, profile=FAKE_PROFILE, adapters=(adapter,))
    assert first.written
    second = build_dataset(dataset_root, profile=FAKE_PROFILE, adapters=(adapter,))
    assert second.written == ()
    assert "manifest.json" in second.unchanged
    assert src_img.read_bytes() == b"stable-bytes"


def test_build_staging_failure_leaves_no_partial_dataset(tmp_path: Path) -> None:
    src_img = _make_source_image(tmp_path / "src" / "a.bin")
    dataset_root = tmp_path / "standardized"
    bad_draft = _make_fake_draft(src_img, counts={"n_unknown": 1})
    with pytest.raises(DatasetError, match="count_unknown"):
        build_dataset(dataset_root, profile=FAKE_PROFILE, adapters=(FakeAdapter(bad_draft),))
    assert not dataset_root.exists()


def test_open_dataset_v1_requires_codec_and_translates(tmp_path: Path) -> None:
    v1_root = _make_v1_dataset(tmp_path / "v1")
    with pytest.raises(DatasetError, match="legacy codec"):
        open_dataset(v1_root, profile=FAKE_PROFILE)

    ds = open_dataset(v1_root, profile=FAKE_PROFILE, legacy_codec=FakeLegacyCodec())
    assert ds.manifest.schema_version == 2
    sol = ds.load_solution("exp_one/grp_a/f1")
    assert sol.counts == {"n_items": 7, "n_secondary": 3}

    # Strict validation rejects v1 until migrated.
    report = validate_dataset(v1_root, profile=FAKE_PROFILE)
    assert report.ok is False
    assert any(issue.code == "legacy_schema_v1" for issue in report.errors)


def test_migrate_v1_to_v2_preserves_images_and_is_idempotent(tmp_path: Path) -> None:
    v1_root = _make_v1_dataset(tmp_path / "v1")
    img_path = v1_root / "images" / "exp_one" / "grp_a" / "f1" / "ch_a.bin"
    original_sha = sha256_file(img_path)
    codec = FakeLegacyCodec()

    dry = migrate_v1_to_v2(v1_root, profile=FAKE_PROFILE, legacy_codec=codec, dry_run=True)
    assert dry.dry_run is True
    assert json.loads((v1_root / "manifest.json").read_text(encoding="utf-8"))["schema_version"] == 1

    migrated = migrate_v1_to_v2(v1_root, profile=FAKE_PROFILE, legacy_codec=codec)
    assert migrated.ok is True
    assert sha256_file(img_path) == original_sha
    assert validate_dataset(v1_root, profile=FAKE_PROFILE).ok is True

    again = migrate_v1_to_v2(v1_root, profile=FAKE_PROFILE, legacy_codec=codec)
    assert again.written == ()
    assert again.details.get("already_v2") is True


def test_validate_strict_catches_errors_and_accepts_declared_exceptions(tmp_path: Path) -> None:
    # Missing manifest.
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    missing = validate_dataset(empty_root, profile=FAKE_PROFILE)
    assert not missing.ok
    assert any(i.code == "manifest_missing" for i in missing.errors)

    # Corrupt solution counts / hash / extra file.
    src_img = _make_source_image(tmp_path / "src" / "a.bin", b"data-1")
    root = tmp_path / "ds"
    build_dataset(root, profile=FAKE_PROFILE, adapters=(FakeAdapter(_make_fake_draft(src_img)),))

    sol_path = root / "solutions" / "exp_one" / "grp_a" / "f1.json"
    sol = json.loads(sol_path.read_text(encoding="utf-8"))
    sol["counts"]["n_items"] = True
    sol["counts"]["n_bogus"] = 1
    sol["gt_quality"] = "exact"
    sol_path.write_text(json.dumps(sol), encoding="utf-8")
    (root / "images" / "exp_one" / "grp_a" / "f1" / "extra.bin").write_bytes(b"extra")

    bad_report = validate_dataset(root, profile=FAKE_PROFILE)
    codes = {i.code for i in bad_report.errors}
    assert "count_type" in codes
    assert "count_unknown" in codes
    assert "exact_count_missing" in codes
    assert "extra_file" in codes

    # Duplicate images require shared_image exception covering both paths.
    dup_a = _make_source_image(tmp_path / "dup" / "a.bin", b"same-bytes")
    dup_b = _make_source_image(tmp_path / "dup" / "b.bin", b"same-bytes")
    dup_root = tmp_path / "dup_ds"
    dup_fields = (
        FieldDraft(
            experiment="exp_dup",
            group="g",
            image_id="f1",
            sample_id="exp_dup/g/f1",
            metadata={"condition": "c", "field_number": 1},
            images=(SourceImage(dup_a, "ch_a.bin", "raw_channel", "ch_a"),),
            solution=SolutionDraft(counts={"n_items": 1}, gt_quality="exact"),
        ),
        FieldDraft(
            experiment="exp_dup",
            group="g",
            image_id="f2",
            sample_id="exp_dup/g/f2",
            metadata={"condition": "c", "field_number": 2},
            images=(SourceImage(dup_b, "ch_a.bin", "raw_channel", "ch_a"),),
            solution=SolutionDraft(counts={"n_items": 2}, gt_quality="exact"),
        ),
    )
    undeclared_draft = DatasetDraft(experiment="exp_dup", groups=("g",), fields=dup_fields)
    with pytest.raises(DatasetError, match="undeclared_duplicate"):
        build_dataset(dup_root, profile=FAKE_PROFILE, adapters=(FakeAdapter(undeclared_draft),))

    declared_draft = DatasetDraft(
        experiment="exp_dup",
        groups=("g",),
        fields=dup_fields,
        exceptions=(
            DatasetException("shared_image", "images/exp_dup/g/f1/ch_a.bin", "shared", "test"),
            DatasetException("shared_image", "images/exp_dup/g/f2/ch_a.bin", "shared", "test"),
        ),
    )
    summary = build_dataset(dup_root, profile=FAKE_PROFILE, adapters=(FakeAdapter(declared_draft),))
    assert summary.ok is True
    assert validate_dataset(dup_root, profile=FAKE_PROFILE).ok is True

    # annotated_only requires excluded and declared exception.
    ann_root = tmp_path / "ann_ds"
    ann_draft = _make_fake_draft(
        src_img,
        role="annotated_only",
        channel=None,
        gt_quality="excluded",
        quality_reasons=("annotated_only",),
        exceptions=(
            DatasetException("annotated_only", "exp_one/grp_a/f1", "no raw source", "test"),
        ),
    )
    assert build_dataset(ann_root, profile=FAKE_PROFILE, adapters=(FakeAdapter(ann_draft),)).ok is True

    # Approximate requires reasons; excluded is accepted for annotated_only.
    approx_root = tmp_path / "approx_ds"
    approx_draft = _make_fake_draft(
        src_img,
        gt_quality="approximate",
        quality_reasons=("amas_approximate",),
    )
    assert build_dataset(approx_root, profile=FAKE_PROFILE, adapters=(FakeAdapter(approx_draft),)).ok is True

    bad_approx_root = tmp_path / "bad_approx_ds"
    bad_approx = _make_fake_draft(src_img, gt_quality="approximate", quality_reasons=())
    with pytest.raises(DatasetError, match="quality_invalid"):
        build_dataset(bad_approx_root, profile=FAKE_PROFILE, adapters=(FakeAdapter(bad_approx),))


def test_validate_hash_size_missing_schema_and_inventory_mismatch(tmp_path: Path) -> None:
    src_img = _make_source_image(tmp_path / "src" / "a.bin", b"original-bytes")
    root = tmp_path / "ds"
    build_dataset(root, profile=FAKE_PROFILE, adapters=(FakeAdapter(_make_fake_draft(src_img)),))

    image_path = root / "images" / "exp_one" / "grp_a" / "f1" / "ch_a.bin"
    image_path.write_bytes(b"tampered-bytes-longer")
    solution_path = root / "solutions" / "exp_one" / "grp_a" / "f1.json"
    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    solution["images"][0]["size"] = 1
    solution["images"][0]["sha256"] = "0" * 64
    solution_path.write_text(json.dumps(solution), encoding="utf-8")

    # Missing solution file + malformed schema (bad count/quality).
    solution["gt_quality"] = "invalid"
    solution_path.write_text(json.dumps(solution), encoding="utf-8")
    report = validate_dataset(root, profile=FAKE_PROFILE)
    codes = {issue.code for issue in report.errors}
    assert "quality_invalid" in codes
    assert "size_mismatch" in codes
    assert "hash_mismatch" in codes

    solution_path.unlink()
    missing_report = validate_dataset(root, profile=FAKE_PROFILE)
    assert any(issue.code == "missing_solution" for issue in missing_report.errors)

    # Manifest malformed JSON.
    (root / "manifest.json").write_text("{not-json", encoding="utf-8")
    bad_manifest = validate_dataset(root, profile=FAKE_PROFILE)
    assert any(issue.code == "manifest_schema" for issue in bad_manifest.errors)

    # Inventory extra file and missing manifest inventory entry are detected.
    clean_root = tmp_path / "clean_ds"
    build_dataset(clean_root, profile=FAKE_PROFILE, adapters=(FakeAdapter(_make_fake_draft(src_img)),))
    manifest = json.loads((clean_root / "manifest.json").read_text(encoding="utf-8"))
    manifest["inventory"] = [item for item in manifest["inventory"] if not item["path"].endswith("ch_a.bin")]
    (clean_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (clean_root / "images" / "exp_one" / "grp_a" / "f1" / "stray.bin").write_bytes(b"stray")
    inv_report = validate_dataset(clean_root, profile=FAKE_PROFILE)
    inv_codes = {issue.code for issue in inv_report.errors}
    assert "extra_file" in inv_codes
    assert any("not listed in manifest inventory" in issue.message for issue in inv_report.errors)
