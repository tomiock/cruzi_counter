"""Architecture guards and contract checks for the Biocounter package layout."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import re
from pathlib import Path
from types import MappingProxyType

import pytest

from biocounter.composition import registry
from biocounter.core import api as core_api
from biocounter.core.errors import (
    BiocounterError,
    ConfigError,
    InputError,
    ProfileContractError,
    StageError,
)
from biocounter.profiles.tcruzi.config import CONFIG_SCHEMA
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review import api as review_api

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "biocounter"
CORE_ROOT = SRC_ROOT / "core"
REVIEW_ROOT = SRC_ROOT / "review"
UI_ROOT = SRC_ROOT / "ui"
PROFILES_ROOT = SRC_ROOT / "profiles"
COMPOSITION_ROOT = SRC_ROOT / "composition"
QT_GUI_ENTRYPOINT = Path("composition") / "gui.py"

IGNORED_DIRS = {
    ".git",
    ".venv",
    ".venv-build",
    ".scratch",
    ".codegraph",
    ".pytest_cache",
    "__pycache__",
    "build",
    "dist",
}
QT_PREFIXES = ("PySide6", "PyQt5", "PyQt6")
TC_RUZI_VOCABULARY = re.compile(
    r"(?i)(?:"
    r"T\.\s*cruzi|cruzi_counter|cruzi\s*counter|"
    r"\b(?:amastigote|trypomastigote|extracellular|cruzi|tcruzi|keyence|"
    r"n_amas|n_tripos|n_extracellular|n_total_parasites|infected_cells|"
    r"n_cells_[a-z0-9_]+|pct_infected|amas_per_infected_cell|"
    r"per_cell_ama_counts)\b"
    r")"
)
CHANNEL_VOCABULARY = re.compile(r"\bCH[124]\b")
REQUIRED_CORE_API = {
    "AssociationParams",
    "AssociationResult",
    "BatchProgress",
    "BatchResult",
    "BiocounterError",
    "ChannelSpec",
    "ClassSpec",
    "ConfigError",
    "ConfigFieldSpec",
    "ConfigGroupSpec",
    "ConfigSchema",
    "ConfigValues",
    "CountPolicy",
    "CountSpec",
    "DiagnosticSpec",
    "FieldFailure",
    "FieldStats",
    "Geometry",
    "HostDetectionResult",
    "HostDetector",
    "HostObject",
    "HostTargetAssociator",
    "ImageAnalysisResult",
    "ImageSet",
    "InputError",
    "LoadedField",
    "MetadataFieldSpec",
    "NucleiParams",
    "Profile",
    "ProfileContractError",
    "Provenance",
    "StageDetections",
    "StageDiagnostics",
    "StageError",
    "StageSpec",
    "Strategies",
    "TargetClassificationResult",
    "TargetDetectionParams",
    "TargetDetectionResult",
    "TargetDetector",
    "TargetObject",
    "TargetClassifier",
    "analyze_image_set",
    "associate",
    "build_dataset",
    "changed_stages",
    "compact_polygon",
    "detect_image_stages",
    "detect_targets",
    "distance_to_host_boundary",
    "effective_border_state",
    "effective_max_distance",
    "estimate_background_and_illumination",
    "extract_border_nuclei",
    "field_scale",
    "load_config_file",
    "load_ground_truth",
    "load_rgb_image",
    "make_merged_rgb",
    "open_dataset",
    "pack_label_map",
    "rasterize_nuclei_labels",
    "read_microscope_metadata",
    "render_overlay",
    "result_from_dict",
    "result_to_dict",
    "run_benchmark",
    "run_batch",
    "save_config_file",
    "segment_nuclei",
    "unpack_label_map",
    "validate_dataset",
    "validate_image_shapes",
}
LEGACY_FLAT_MODULES = (
    "biocounter.config",
    "biocounter.io_utils",
    "biocounter.nuclei",
    "biocounter.parasites",
    "biocounter.associate",
    "biocounter.export_excel",
    "biocounter.overlay",
    "biocounter.palette",
    "biocounter.review_state",
    "biocounter.nuclear_review",
    "biocounter.gui",
    "biocounter.pipeline",
    "biocounter.review_editor",
    "biocounter.review_canvas",
    "biocounter.radial_menu",
)
LEGACY_PUBLIC_NAMES = (
    "DetectionConfig",
    "NucleusDetection",
    "ParasiteDetection",
    "ImageStats",
    "NucleiDiagnostics",
    "ParasiteDiagnostics",
)


def _iter_python_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if any(part in IGNORED_DIRS for part in relative.parts):
            continue
        files.append(path)
    return files


def _vocabulary_violations(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    matches = list(TC_RUZI_VOCABULARY.finditer(text))
    matches.extend(CHANNEL_VOCABULARY.finditer(text))
    return [
        f"{path.relative_to(REPO_ROOT)} contains forbidden token {match.group(0)!r}"
        for match in matches
    ]


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.append(node.module)
    return modules


def _resolved_imports(path: Path, src_root: Path = SRC_ROOT) -> list[str]:
    relative = path.relative_to(src_root).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    package_parts = [
        "biocounter",
        *(parts if path.name == "__init__.py" else parts[:-1]),
    ]
    package = ".".join(package_parts)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                modules.append(node.module or "")
                continue
            base_parts = package.split(".") if package else []
            up = node.level - 1
            if up:
                base_parts = base_parts[: max(0, len(base_parts) - up)]
            if node.module:
                base_parts.extend(node.module.split("."))
            modules.append(".".join(base_parts))
    return modules


def _layer_disallowed_imports(
    path: Path, src_root: Path = SRC_ROOT
) -> list[str]:
    relative = path.relative_to(src_root)
    layer = relative.parts[0] if relative.parts else ""
    violations: list[str] = []
    for module in _resolved_imports(path, src_root):
        if not module:
            continue
        if layer == "core":
            if module.startswith(QT_PREFIXES) or (
                module.startswith("biocounter")
                and not (module == "biocounter.core" or module.startswith("biocounter.core."))
            ):
                violations.append(module)
        elif layer == "review":
            if module.startswith(QT_PREFIXES) or module.startswith(
                ("biocounter.ui", "biocounter.profiles", "biocounter.composition")
            ):
                violations.append(module)
            elif module.startswith("biocounter.core") and module not in {
                "biocounter.core.api",
                "biocounter.core.contracts",
            }:
                violations.append(module)
        elif layer == "ui":
            if module.startswith(("biocounter.profiles", "biocounter.composition")):
                violations.append(module)
            elif module.startswith("biocounter.core") and module != "biocounter.core.api":
                violations.append(module)
            elif module.startswith("biocounter.review") and module != "biocounter.review.api":
                violations.append(module)
        elif layer == "profiles":
            if module.startswith(QT_PREFIXES) or module.startswith(
                ("biocounter.ui", "biocounter.composition", "openpyxl")
            ):
                violations.append(module)
            elif module.startswith("biocounter.core") and module not in {
                "biocounter.core.api",
                "biocounter.core.contracts",
            }:
                violations.append(module)
            elif module.startswith("biocounter.review") and module not in {
                "biocounter.review.api",
                "biocounter.review.contracts",
            }:
                violations.append(module)
        elif layer == "composition":
            if path.name == "engine.py" and (
                module.startswith(QT_PREFIXES) or module.startswith("biocounter.ui")
            ):
                violations.append(module)
            elif module.startswith("biocounter.core") and module != "biocounter.core.api":
                violations.append(module)
            elif module.startswith("biocounter.review") and module != "biocounter.review.api":
                violations.append(module)
            elif module.startswith("biocounter.ui") and module not in {
                "biocounter.ui.gui",
                "biocounter.ui",
            }:
                violations.append(module)
            elif module.startswith(QT_PREFIXES) and relative != QT_GUI_ENTRYPOINT:
                violations.append(module)
    return violations


def _core_disallowed_imports(
    path: Path, src_root: Path = SRC_ROOT
) -> list[str]:
    return _layer_disallowed_imports(path, src_root)


def _review_disallowed_imports(
    path: Path, src_root: Path = SRC_ROOT
) -> list[str]:
    return _layer_disallowed_imports(path, src_root)


def test_no_unexpected_top_level_modules() -> None:
    unexpected = sorted(
        path.name
        for path in SRC_ROOT.glob("*.py")
        if path.name != "__init__.py"
    )
    assert unexpected == []


def test_no_legacy_cruzi_counter_imports() -> None:
    violations: list[str] = []
    for path in _iter_python_files(REPO_ROOT):
        for module in _imported_modules(path):
            if module == "cruzi_counter" or module.startswith("cruzi_counter."):
                violations.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert violations == []


def test_qt_imports_stay_in_ui_modules() -> None:
    violations: list[str] = []
    for path in _iter_python_files(SRC_ROOT):
        relative = path.relative_to(SRC_ROOT)
        if relative.parts[0] == "ui" or relative == QT_GUI_ENTRYPOINT:
            continue
        for module in _imported_modules(path):
            if module.startswith(QT_PREFIXES):
                violations.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert violations == []


def test_core_does_not_import_qt_or_other_packages() -> None:
    violations: list[str] = []
    for path in _iter_python_files(CORE_ROOT):
        for module in _core_disallowed_imports(path):
            violations.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert violations == []


def test_core_import_guard_detects_relative_escape(tmp_path: Path) -> None:
    fake_src = tmp_path / "src" / "biocounter"
    fake_module = fake_src / "core" / "detection" / "escaped.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.write_text(
        "from ...profiles.tcruzi.config import CONFIG_SCHEMA\n",
        encoding="utf-8",
    )
    resolved = _resolved_imports(fake_module, fake_src)
    assert "biocounter.profiles.tcruzi.config" in resolved
    assert _core_disallowed_imports(fake_module, fake_src) == [
        "biocounter.profiles.tcruzi.config"
    ]


def test_core_has_no_tcruzi_profile_vocabulary() -> None:
    violations: list[str] = []
    for path in _iter_python_files(CORE_ROOT):
        violations.extend(_vocabulary_violations(path))
    assert violations == []


def test_review_does_not_import_qt_ui_profiles_composition_or_core_internals() -> None:
    violations: list[str] = []
    for path in _iter_python_files(REVIEW_ROOT):
        for module in _review_disallowed_imports(path):
            violations.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert violations == []


def test_review_has_no_tcruzi_vocabulary() -> None:
    violations: list[str] = []
    for path in _iter_python_files(REVIEW_ROOT):
        violations.extend(_vocabulary_violations(path))
    assert violations == []


def test_ui_does_not_import_profiles_composition_or_core_review_internals() -> None:
    violations: list[str] = []
    for path in _iter_python_files(UI_ROOT):
        for module in _layer_disallowed_imports(path):
            violations.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert violations == []


def test_ui_has_no_tcruzi_vocabulary() -> None:
    violations: list[str] = []
    for path in _iter_python_files(UI_ROOT):
        violations.extend(_vocabulary_violations(path))
    assert violations == []


def test_profiles_tcruzi_does_not_import_qt_ui_openpyxl_composition_or_core_internals() -> None:
    violations: list[str] = []
    for path in _iter_python_files(PROFILES_ROOT):
        for module in _layer_disallowed_imports(path):
            violations.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert violations == []


def test_composition_has_no_tcruzi_vocabulary_except_registry() -> None:
    violations: list[str] = []
    for path in _iter_python_files(COMPOSITION_ROOT):
        if path == COMPOSITION_ROOT / "registry.py":
            continue
        violations.extend(_vocabulary_violations(path))
    assert violations == []


def test_composition_engine_has_no_ui_or_qt_imports() -> None:
    path = COMPOSITION_ROOT / "engine.py"
    violations = [
        module
        for module in _resolved_imports(path)
        if module.startswith(QT_PREFIXES) or module.startswith("biocounter.ui")
    ]
    assert violations == []


def test_composition_is_the_only_importer_of_concrete_profiles() -> None:
    violations: list[str] = []
    for path in _iter_python_files(SRC_ROOT):
        relative = path.relative_to(SRC_ROOT)
        if relative.parts[0] in {"profiles", "composition"}:
            continue
        for module in _resolved_imports(path):
            if module.startswith("biocounter.profiles"):
                violations.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert violations == []


def test_core_does_not_import_openpyxl() -> None:
    violations: list[str] = []
    for path in _iter_python_files(CORE_ROOT):
        for module in _imported_modules(path):
            if module == "openpyxl" or module.startswith("openpyxl."):
                violations.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert violations == []


def test_profiles_tcruzi_excel_does_not_import_openpyxl() -> None:
    path = SRC_ROOT / "profiles" / "tcruzi" / "excel.py"
    imports = _resolved_imports(path)
    assert not any(
        module == "openpyxl" or module.startswith("openpyxl.") for module in imports
    )


def test_wrappers_import_only_public_apis() -> None:
    allowed_biocounter_modules = {
        "biocounter.core.api",
        "biocounter.core.data",
        "biocounter.core.evaluation",
        "biocounter.review.api",
        "biocounter.composition.registry",
    }
    wrappers = sorted((REPO_ROOT / "scripts").glob("*.py"))
    data_tool = REPO_ROOT / "data" / "tools" / "standardize_data.py"
    if data_tool.exists():
        wrappers.append(data_tool)
    violations: list[str] = []
    for path in wrappers:
        for module in _imported_modules(path):
            if module.startswith("biocounter") and module not in allowed_biocounter_modules:
                violations.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert violations == []


def test_final_entrypoints_point_to_composition_roots() -> None:
    launcher_tree = ast.parse(
        (REPO_ROOT / "launcher.py").read_text(encoding="utf-8"),
        filename="launcher.py",
    )
    launcher_modules = {
        node.module
        for node in ast.walk(launcher_tree)
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
    }
    assert launcher_modules
    assert all(module == "biocounter.composition.gui" for module in launcher_modules)
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'biocounter = "biocounter.composition.gui:main"' in pyproject
    assert 'biocounter-engine = "biocounter.composition.engine:main"' in pyproject


def test_core_overlay_requires_injected_style_and_labels() -> None:
    parameters = inspect.signature(core_api.render_overlay).parameters
    assert parameters["style"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["labels"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["style"].default is inspect.Parameter.empty
    assert parameters["labels"].default is inspect.Parameter.empty


def test_review_api_exports_public_contracts_and_service() -> None:
    required = {
        "ExcelSpec",
        "OverlaySpec",
        "ReviewedField",
        "ReviewPolicy",
        "ReviewProfile",
        "ReviewService",
        "ReviewState",
        "SessionData",
        "UiMetadata",
        "export_to_excel",
        "load_session",
        "save_session",
    }
    missing = sorted(name for name in required if not hasattr(review_api, name))
    assert missing == []
    assert len(review_api.__all__) == len(set(review_api.__all__))
    assert callable(review_api.ReviewService)
    assert callable(review_api.export_to_excel)


def test_legacy_flat_modules_and_public_aliases_are_removed() -> None:
    for module in LEGACY_FLAT_MODULES:
        assert importlib.util.find_spec(module) is None
    for name in LEGACY_PUBLIC_NAMES:
        assert name not in core_api.__all__
        assert not hasattr(core_api, name)


def test_core_api_exports_public_contracts_and_error_hierarchy() -> None:
    missing = sorted(name for name in REQUIRED_CORE_API if not hasattr(core_api, name))
    assert missing == []
    assert len(core_api.__all__) == len(set(core_api.__all__))
    for error_cls in (ConfigError, InputError, StageError, ProfileContractError):
        assert issubclass(error_cls, BiocounterError)
    assert callable(core_api.analyze_image_set)
    assert callable(core_api.detect_image_stages)
    assert callable(core_api.run_batch)


def test_profile_registry_and_tcruzi_contract_shape() -> None:
    assert registry.profile_ids() == ("tcruzi",)
    assert isinstance(registry.PROFILES, MappingProxyType)
    assert registry.get_profile() is TCRUZI_PROFILE
    with pytest.raises(ProfileContractError, match="Unknown profile"):
        registry.get_profile("missing")
    assert TCRUZI_PROFILE.profile_id == "tcruzi"
    assert TCRUZI_PROFILE.profile_version == 1
    assert TCRUZI_PROFILE.config_schema is CONFIG_SCHEMA
    assert len(CONFIG_SCHEMA.fields) == 42

    stages = {stage.id: stage for stage in TCRUZI_PROFILE.stages}
    assert stages["target_classification"].depends_on == ("target_detection",)
    assert set(stages["association"].depends_on) == {
        "host_detection",
        "target_classification",
    }
    methods = {
        "host_detector": "detect",
        "target_detector": "detect",
        "target_classifier": "classify",
        "associator": "associate",
    }
    for stage in TCRUZI_PROFILE.stages:
        strategy = getattr(TCRUZI_PROFILE.strategies, stage.strategy_kind)
        assert isinstance(strategy.strategy_id, str) and strategy.strategy_id
        assert callable(getattr(strategy, methods[stage.strategy_kind]))
    assert callable(TCRUZI_PROFILE.strategies.count_policy.compute)
