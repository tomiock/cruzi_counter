"""Headless CLI entrypoint for Biocounter engine (`biocounter-engine`)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

from PIL import Image

from .. import __version__
from ..core.api import (
    BatchProgress,
    BatchResult,
    BiocounterError,
    ConfigError,
    ConfigFieldSpec,
    ConfigValues,
    FieldFailure,
    ImageAnalysisResult,
    ImageSet,
    InputError,
    Profile,
    ProfileContractError,
    StageDiagnostics,
    apply_channel_color,
    load_rgb_image,
    make_merged_rgb,
    render_overlay,
    run_batch,
)
from ..review.api import (
    ReviewedField,
    ReviewState,
    SessionData,
    export_to_excel,
    save_session,
)
from .registry import (
    DEFAULT_PROFILE_ID,
    discover_image_sets,
    get_profile,
    image_set_from_channels,
    profile_ids,
)

SCHEMA_VERSION = 1
_UNSAFE_OVERLAY_FILENAME_RE = re.compile(r'[\x00-\x1f<>:"/\\|?*]+')


def _safe_overlay_filename(sample_id: str) -> str:
    stem = _UNSAFE_OVERLAY_FILENAME_RE.sub("_", sample_id).strip(" .")
    stem = stem[:120] or "sample"
    digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:8]
    return f"{stem}_{digest}.png"


def _err(message: str) -> None:
    print(f"Error: {message}", file=sys.stderr)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except OSError:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _profile_summary_dict(profile: Profile) -> dict[str, Any]:
    stages = []
    for stage in profile.stages:
        strategy = getattr(profile.strategies, stage.strategy_kind, None)
        strategy_id = getattr(strategy, "strategy_id", "") if strategy is not None else ""
        stages.append(
            {
                "id": stage.id,
                "label": stage.label,
                "strategy_kind": stage.strategy_kind,
                "strategy_id": strategy_id,
            }
        )
    return {
        "id": profile.profile_id,
        "version": profile.profile_version,
        "stages": stages,
    }


def _stage_strategy_ids(profile: Profile) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for stage in profile.stages:
        strategy = getattr(profile.strategies, stage.strategy_kind, None)
        mapping[stage.id] = (
            getattr(strategy, "strategy_id", "") if strategy is not None else ""
        )
    return mapping


def _config_field_dict(spec: ConfigFieldSpec) -> dict[str, Any]:
    return {
        "key": spec.key,
        "kind": spec.kind,
        "default": spec.default,
        "stage": spec.stage,
        "ui_group": spec.ui_group,
        "label": spec.label,
        "min": spec.min,
        "max": spec.max,
        "step": spec.step,
        "choices": list(spec.choices) if spec.choices is not None else None,
        "help": spec.help,
    }


def _load_config_for_profile(config_path: Path, profile: Profile) -> ConfigValues:
    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Could not read config file {config_path}: {exc}") from exc
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in config file {config_path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ConfigError(
            f"Config file {config_path} must contain a JSON object"
        )

    if "values" in payload and isinstance(payload["values"], Mapping):
        doc_profile = payload.get("profile")
        if isinstance(doc_profile, Mapping):
            doc_profile_id = doc_profile.get("id")
            if doc_profile_id is not None and str(doc_profile_id) != profile.profile_id:
                raise ConfigError(
                    f"Config profile.id {doc_profile_id!r} does not match --profile {profile.profile_id!r}"
                )
        overrides = dict(payload["values"])
    else:
        overrides = dict(payload)

    defaults = ConfigValues.defaults(profile.config_schema)
    return defaults.with_values(overrides)


def _format_diagnostics(diags: Mapping[str, StageDiagnostics]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stage_id, diag in diags.items():
        out[stage_id] = {
            "stage_id": diag.stage_id,
            "duration_ms": round(float(diag.duration_ms), 3),
            "counts": dict(diag.counts),
            "metrics": dict(diag.metrics),
            "warnings": list(diag.warnings),
        }
    return out


def _serialize_geometry(geom: Any) -> dict[str, Any]:
    return {
        "x": float(geom.x),
        "y": float(geom.y),
        "area": int(geom.area),
        "solidity": float(geom.solidity),
        "equiv_radius": (
            None if geom.equiv_radius is None else float(geom.equiv_radius)
        ),
        "contour_xy": (
            None
            if geom.contour_xy is None
            else [[float(pt[0]), float(pt[1])] for pt in geom.contour_xy]
        ),
        "mean_intensity": (
            None if geom.mean_intensity is None else float(geom.mean_intensity)
        ),
        "peak_intensity": (
            None if geom.peak_intensity is None else float(geom.peak_intensity)
        ),
    }


def _serialize_host(host: Any) -> dict[str, Any]:
    return {
        "id": int(host.id),
        "geometry": _serialize_geometry(host.geometry),
        "class_id": host.class_id,
        "touches_border": bool(host.touches_border),
        "border_state": host.border_state,
        "manual": bool(host.manual),
        "uncertain": bool(host.uncertain),
        "uncertainty_reason": host.uncertainty_reason,
        "confidence": None if host.confidence is None else float(host.confidence),
        "measurements": {str(k): float(v) for k, v in host.measurements.items()},
    }


def _serialize_target(target: Any) -> dict[str, Any]:
    return {
        "id": int(target.id),
        "geometry": _serialize_geometry(target.geometry),
        "class_id": target.class_id,
        "host_id": None if target.host_id is None else int(target.host_id),
        "manual": bool(target.manual),
        "uncertain": bool(target.uncertain),
        "uncertainty_reason": target.uncertainty_reason,
        "confidence": None if target.confidence is None else float(target.confidence),
        "measurements": {str(k): float(v) for k, v in target.measurements.items()},
        "count_state": getattr(target, "count_state", None),
    }


def _serialize_result(
    result: ImageAnalysisResult,
    profile: Profile,
    *,
    include_diagnostics: bool = False,
    include_objects: bool = False,
) -> dict[str, Any]:
    metadata = {
        spec.key: result.image_set.metadata[spec.key]
        for spec in profile.metadata_fields
        if spec.key in result.image_set.metadata
    }
    stats_values: dict[str, Any] = {}
    for spec in profile.counts:
        raw_val = result.stats.values.get(spec.id, 0)
        if spec.decimals is not None and isinstance(raw_val, float):
            stats_values[spec.id] = round(raw_val, spec.decimals)
        else:
            stats_values[spec.id] = raw_val
    stats_doc: dict[str, Any] = {"values": stats_values}
    if include_objects:
        stats_doc["per_host_counts"] = {
            str(host_id): dict(counts)
            for host_id, counts in result.stats.per_host_counts.items()
        }

    prov = result.provenance
    provenance_doc = {
        "profile_id": prov.profile_id if prov is not None else profile.profile_id,
        "profile_version": (
            prov.profile_version if prov is not None else profile.profile_version
        ),
        "stage_strategy_ids": (
            dict(prov.stage_strategy_ids)
            if prov is not None
            else _stage_strategy_ids(profile)
        ),
    }

    item: dict[str, Any] = {
        "sample_id": result.image_set.sample_id,
        "metadata": metadata,
        "stats": stats_doc,
        "provenance": provenance_doc,
        "status": "ok",
    }
    if include_diagnostics:
        item["diagnostics"] = _format_diagnostics(result.diagnostics)
    if include_objects:
        item["hosts"] = [_serialize_host(h) for h in result.hosts]
        item["border_hosts"] = [_serialize_host(h) for h in result.border_hosts]
        item["targets"] = [_serialize_target(t) for t in result.targets]
    return item


def _serialize_error(failure: FieldFailure) -> dict[str, str]:
    return asdict(failure)


def _build_session(
    batch: BatchResult,
    *,
    root_dir: Path,
    config: ConfigValues,
    profile: Profile,
) -> SessionData:
    reviewed = [
        ReviewedField(
            result=res,
            review_state=ReviewState(profile=profile),
            reviewed=False,
        )
        for res in batch.results
    ]
    return SessionData(
        root_dir=str(root_dir),
        config=config,
        results=reviewed,
        errors=list(batch.errors),
        cancelled=batch.cancelled,
    )


def _write_overlays(
    results: Sequence[ImageAnalysisResult],
    overlays_dir: Path,
    profile: Profile,
) -> int:
    overlays_dir.mkdir(parents=True, exist_ok=True)
    overlay_meta = getattr(getattr(profile, "ui", None), "overlay", None)
    if overlay_meta is None:
        raise ProfileContractError("Profile does not define overlay metadata.")
    host_id = target_id = None
    host_color = target_color = None
    for spec in getattr(profile, "channels", ()) or ():
        if getattr(spec, "role", None) == "host" and host_id is None:
            host_id = str(spec.id)
            host_color = getattr(spec, "color", None)
        elif getattr(spec, "role", None) == "target" and target_id is None:
            target_id = str(spec.id)
            target_color = getattr(spec, "color", None)
    if host_id is None or target_id is None:
        raise ProfileContractError("Profile must declare host and target channels.")
    used_names: set[str] = set()
    for res in results:
        ch_map = res.image_set.channels
        ch1 = apply_channel_color(load_rgb_image(ch_map[host_id]), host_color)
        ch2 = apply_channel_color(load_rgb_image(ch_map[target_id]), target_color)
        ch4 = make_merged_rgb(ch1, ch2)
        ov = render_overlay(
            ch4,
            res.hosts,
            res.targets,
            res.stats,
            style=overlay_meta.style,
            labels=overlay_meta.labels,
        )
        filename = _safe_overlay_filename(res.image_set.sample_id)
        if filename in used_names:
            stem = Path(filename).stem
            counter = 2
            while f"{stem}_{counter}.png" in used_names:
                counter += 1
            filename = f"{stem}_{counter}.png"
        used_names.add(filename)
        tmp = overlays_dir / f".{filename}.tmp"
        try:
            Image.fromarray(ov).save(tmp, format="PNG")
            tmp.replace(overlays_dir / filename)
        except OSError:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise
    return len(results)


def _cmd_profiles(args: argparse.Namespace) -> int:
    items = [_profile_summary_dict(get_profile(pid)) for pid in profile_ids()]
    if args.json:
        print(json.dumps({"profiles": items}, ensure_ascii=False, separators=(",", ":")))
        return 0
    print(f"{'id':<12} {'version':<8} stages")
    for item in items:
        stages_str = ", ".join(
            f"{s['id']}={s['strategy_id']}" for s in item["stages"]
        )
        print(f"{item['id']:<12} {item['version']:<8} {stages_str}")
    return 0


def _cmd_config(args: argparse.Namespace) -> int:
    try:
        profile = get_profile(args.profile)
    except ProfileContractError as exc:
        _err(str(exc))
        return 2
    schema = profile.config_schema
    defaults = ConfigValues.defaults(schema)
    if args.json:
        doc = {
            "profile": _profile_summary_dict(profile),
            "groups": [
                {"id": g.id, "label": g.label} for g in schema.groups
            ],
            "schema": [_config_field_dict(f) for f in schema.fields],
            "values": dict(defaults.values),
        }
        print(json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
        return 0
    print(f"{'key':<32} {'kind':<8} {'default':<12} {'stage':<22} {'ui_group':<14} label")
    for f in schema.fields:
        print(
            f"{f.key:<32} {f.kind:<8} {str(f.default):<12} {f.stage:<22} {f.ui_group:<14} {f.label}"
        )
    return 0


def _resolve_analyze_inputs(
    args: argparse.Namespace, profile: Profile
) -> tuple[list[ImageSet], Path]:
    has_input = args.input is not None
    has_ch = args.ch1 is not None or args.ch2 is not None
    if has_input and has_ch:
        raise InputError("INPUT and --ch1/--ch2 are mutually exclusive.")
    if not has_input and not has_ch:
        raise InputError("Provide either INPUT directory or --ch1 and --ch2.")

    if has_ch:
        if args.input_format is not None:
            raise InputError("--input-format is only valid with positional INPUT.")
        if args.ch1 is None or args.ch2 is None:
            raise InputError("Both --ch1 and --ch2 are required in single-field mode.")
        metadata: dict[str, Any] = {}
        if args.condition is not None:
            metadata["condition"] = args.condition
        if args.timepoint is not None:
            metadata["timepoint"] = args.timepoint
        if args.field_number is not None:
            metadata["field_number"] = args.field_number
        image_set = image_set_from_channels(
            args.ch1,
            args.ch2,
            sample_id=args.sample_id,
            metadata=metadata,
            profile_id=profile.profile_id,
        )
        paths = [str(p.resolve()) for p in image_set.channels.values()]
        common_root = Path(os.path.commonpath(paths))
        if common_root.is_file():
            common_root = common_root.parent
        return [image_set], common_root

    if any(
        v is not None
        for v in (args.sample_id, args.condition, args.timepoint, args.field_number)
    ):
        raise InputError(
            "--sample-id, --condition, --timepoint, and --field-number are only valid in --ch1/--ch2 mode."
        )
    input_format = args.input_format or "auto"
    image_sets = discover_image_sets(
        args.input, profile_id=profile.profile_id, input_format=input_format
    )
    if not image_sets:
        raise InputError(f"No image sets found in {args.input}")
    return image_sets, Path(args.input)


def _cmd_analyze(args: argparse.Namespace) -> int:
    if args.jobs < 1:
        _err(f"--jobs must be >= 1, got {args.jobs}")
        return 2
    try:
        profile = get_profile(args.profile)
        cfg = (
            _load_config_for_profile(args.config, profile)
            if args.config is not None
            else ConfigValues.defaults(profile.config_schema)
        )
        image_sets, root_dir = _resolve_analyze_inputs(args, profile)
    except BiocounterError as exc:
        _err(str(exc))
        return 2

    def _progress(p: BatchProgress) -> None:
        print(f"[{p.done}/{p.total}] {p.sample_id}", file=sys.stderr)

    try:
        batch = run_batch(
            image_sets,
            profile,
            cfg,
            progress_cb=_progress,
            max_workers=args.jobs,
        )
    except BiocounterError as exc:
        _err(str(exc))
        return 2

    doc = {
        "schema_version": SCHEMA_VERSION,
        "profile": {
            "id": profile.profile_id,
            "version": profile.profile_version,
            "stage_strategy_ids": _stage_strategy_ids(profile),
        },
        "config": dict(cfg.values),
        "summary": {
            "total_fields": len(batch.results) + len(batch.errors),
            "succeeded": len(batch.results),
            "failed": len(batch.errors),
        },
        "results": [
            _serialize_result(
                res,
                profile,
                include_diagnostics=args.diagnostics,
                include_objects=args.include_objects,
            )
            for res in batch.results
        ],
        "errors": [_serialize_error(err) for err in batch.errors],
    }
    json_line = json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n"

    session: SessionData | None = None
    try:
        if args.session is not None:
            session = _build_session(batch, root_dir=root_dir, config=cfg, profile=profile)
            save_session(session, args.session, profile)
        if args.excel is not None:
            if session is None:
                session = _build_session(batch, root_dir=root_dir, config=cfg, profile=profile)
            export_to_excel(
                session.results,
                args.excel,
                profile=profile,
                embed_images=True,
            )
        if args.overlays_dir is not None:
            count = _write_overlays(batch.results, args.overlays_dir, profile)
            print(
                f"Saved {count} overlay PNGs to: {args.overlays_dir}",
                file=sys.stderr,
            )
        if args.output is not None and str(args.output) != "-":
            _atomic_write_text(Path(args.output), json_line)
        else:
            sys.stdout.write(json_line)
    except (BiocounterError, OSError, ValueError) as exc:
        _err(str(exc))
        return 2

    if batch.errors:
        print(
            f"Completed with {len(batch.errors)} failed field(s).",
            file=sys.stderr,
        )
        return 1
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biocounter-engine",
        description="Headless Biocounter analysis engine CLI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  biocounter-engine profiles --json\n"
            "  biocounter-engine config --profile <profile-id> --json > params.json\n"
            "  biocounter-engine analyze data/ --config params.json --diagnostics --output result.json\n"
            "  biocounter-engine analyze --ch1 4hpi_1_ch1.tif --ch2 4hpi_1_ch2.tif --include-objects\n"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"biocounter {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_profiles = sub.add_parser(
        "profiles",
        help="List statically registered analysis profiles.",
    )
    p_profiles.add_argument(
        "--json",
        action="store_true",
        help="Emit compact JSON instead of a text table.",
    )
    p_profiles.set_defaults(handler=_cmd_profiles)

    p_config = sub.add_parser(
        "config",
        help="Show configuration schema and default values for a profile.",
    )
    p_config.add_argument(
        "--profile",
        default=DEFAULT_PROFILE_ID,
        help=f"Profile ID (default: {DEFAULT_PROFILE_ID}).",
    )
    p_config.add_argument(
        "--json",
        action="store_true",
        help="Emit editable JSON template with schema and defaults.",
    )
    p_config.set_defaults(handler=_cmd_config)

    p_analyze = sub.add_parser(
        "analyze",
        help="Analyze a folder/dataset or a single channel pair and emit JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  biocounter-engine analyze data/standardized --profile <profile-id> --output result.json\n"
            "  biocounter-engine analyze data/ --session sesion.json --excel out.xlsx --overlays-dir ov\n"
            "  biocounter-engine analyze --ch1 a_ch1.tif --ch2 a_ch2.tif --sample-id s1 --include-objects\n"
        ),
    )
    p_analyze.add_argument(
        "input",
        nargs="?",
        type=Path,
        help="Standardized dataset root or legacy folder (exclusive with --ch1/--ch2).",
    )
    p_analyze.add_argument("--ch1", type=Path, default=None, help="ch1 TIFF path.")
    p_analyze.add_argument("--ch2", type=Path, default=None, help="ch2 TIFF path.")
    p_analyze.add_argument(
        "--input-format",
        choices=("auto", "standardized", "folder"),
        default=None,
        help="Input layout override for positional INPUT (default: auto).",
    )
    p_analyze.add_argument(
        "--profile",
        default=DEFAULT_PROFILE_ID,
        help=f"Profile ID (default: {DEFAULT_PROFILE_ID}).",
    )
    p_analyze.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Config JSON file (full `config --json` document or flat partial overrides).",
    )
    p_analyze.add_argument("--sample-id", default=None, help="Override sample_id (single-field mode).")
    p_analyze.add_argument("--condition", default=None, help="Override condition metadata (single-field mode).")
    p_analyze.add_argument("--timepoint", default=None, help="Override timepoint metadata (single-field mode).")
    p_analyze.add_argument("--field-number", type=int, default=None, help="Override field_number metadata (single-field mode).")
    p_analyze.add_argument(
        "--output",
        default="-",
        help="Output JSON path (atomic write), or '-' for stdout (default: -).",
    )
    p_analyze.add_argument(
        "--diagnostics",
        action="store_true",
        help="Include per-stage diagnostics in each result.",
    )
    p_analyze.add_argument(
        "--include-objects",
        action="store_true",
        help="Include hosts, border_hosts, targets, and stats.per_host_counts.",
    )
    p_analyze.add_argument(
        "--session",
        type=Path,
        default=None,
        help="Optional v4 session JSON output path.",
    )
    p_analyze.add_argument(
        "--excel",
        type=Path,
        default=None,
        help="Optional Excel (.xlsx) report output path.",
    )
    p_analyze.add_argument(
        "--overlays-dir",
        type=Path,
        default=None,
        help="Optional directory for annotated overlay PNGs.",
    )
    p_analyze.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of worker threads >= 1 (default: 1).",
    )
    p_analyze.set_defaults(handler=_cmd_analyze)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the `biocounter-engine` CLI and return an exit code (0, 1, or 2)."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 2
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
