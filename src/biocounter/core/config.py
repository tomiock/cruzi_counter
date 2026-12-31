"""Generic immutable configuration schemas and validated values."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

from .errors import ConfigError

ConfigKind = Literal["int", "float", "bool", "str", "enum"]


@dataclass(frozen=True)
class ConfigFieldSpec:
    key: str
    kind: ConfigKind
    default: Any
    stage: str
    ui_group: str
    label: str
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    choices: tuple[Any, ...] = ()
    help: str = ""

    def coerce(self, value: Any) -> Any:
        if self.kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"Config '{self.key}' must be an integer, got {value!r}")
            coerced: Any = int(value)
        elif self.kind == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"Config '{self.key}' must be a number, got {value!r}")
            coerced = float(value)
        elif self.kind == "bool":
            if not isinstance(value, bool):
                raise ConfigError(f"Config '{self.key}' must be a boolean, got {value!r}")
            coerced = bool(value)
        elif self.kind == "str":
            if not isinstance(value, str):
                raise ConfigError(f"Config '{self.key}' must be a string, got {value!r}")
            coerced = str(value)
        elif self.kind == "enum":
            if value not in self.choices:
                raise ConfigError(
                    f"Config '{self.key}' must be one of {self.choices!r}, got {value!r}"
                )
            coerced = value
        else:  # pragma: no cover - guarded by type annotation/runtime choices
            raise ConfigError(f"Unsupported config kind {self.kind!r} for '{self.key}'")
        if self.min is not None and coerced < self.min:
            raise ConfigError(
                f"Config '{self.key}'={coerced!r} is below minimum {self.min!r}"
            )
        if self.max is not None and coerced > self.max:
            raise ConfigError(
                f"Config '{self.key}'={coerced!r} is above maximum {self.max!r}"
            )
        return coerced


@dataclass(frozen=True)
class ConfigGroupSpec:
    id: str
    label: str
    order: int


class ConfigSchema:
    """Single source of truth for field definitions and stage partitioning."""

    def __init__(
        self,
        fields: tuple[ConfigFieldSpec, ...],
        groups: tuple[ConfigGroupSpec, ...] = (),
    ) -> None:
        self.fields = tuple(fields)
        self.groups = tuple(groups)
        by_key: dict[str, ConfigFieldSpec] = {}
        bypass: dict[str, list[ConfigFieldSpec]] = {}
        by_group: dict[str, list[ConfigFieldSpec]] = {}
        for spec in self.fields:
            if spec.key in by_key:
                raise ConfigError(f"Duplicate config field key {spec.key!r}")
            by_key[spec.key] = spec
            bypass.setdefault(spec.stage, []).append(spec)
            by_group.setdefault(spec.ui_group, []).append(spec)
        group_ids = {g.id for g in self.groups}
        for group_id in by_group:
            if group_id not in group_ids:
                raise ConfigError(f"Config fields refer to unknown ui_group {group_id!r}")
        self.fields_by_key: Mapping[str, ConfigFieldSpec] = dict(by_key)
        self.fields_by_stage: Mapping[str, tuple[ConfigFieldSpec, ...]] = {
            key: tuple(value) for key, value in bypass.items()
        }
        self.fields_by_ui_group: Mapping[str, tuple[ConfigFieldSpec, ...]] = {
            key: tuple(value) for key, value in by_group.items()
        }
        self._validate_defaults()

    def _validate_defaults(self) -> None:
        for spec in self.fields:
            spec.coerce(spec.default)

    def __copy__(self) -> "ConfigSchema":
        return self

    def __deepcopy__(self, memo: dict) -> "ConfigSchema":
        return self

    def field(self, key: str) -> ConfigFieldSpec:
        try:
            return self.fields_by_key[key]
        except KeyError as exc:
            raise ConfigError(f"Unknown config key: {key}") from exc

    def validate(self, data: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(data, Mapping):
            raise ConfigError(f"Config payload must be a JSON object, got {type(data).__name__}")
        unknown = sorted(key for key in data if key not in self.fields_by_key)
        if unknown:
            raise ConfigError(f"Unknown config key(s): {', '.join(unknown)}")
        missing = [spec.key for spec in self.fields if spec.key not in data]
        if missing:
            raise ConfigError(f"Missing config key(s): {', '.join(missing)}")
        result: dict[str, Any] = {}
        for spec in self.fields:
            result[spec.key] = spec.coerce(data[spec.key])
        return result

    def defaults(self) -> dict[str, Any]:
        return {spec.key: spec.coerce(spec.default) for spec in self.fields}

    def changed_stages(
        self, old: "ConfigValues", new: "ConfigValues"
    ) -> dict[str, bool]:
        if old.schema is not self or new.schema is not self:
            raise ConfigError("ConfigValues do not belong to this ConfigSchema")
        changed: dict[str, bool] = {stage: False for stage in self.fields_by_stage}
        for spec in self.fields:
            if old.values[spec.key] != new.values[spec.key]:
                changed[spec.stage] = True
        return changed


def changed_stages(
    schema: ConfigSchema, old: ConfigValues, new: ConfigValues
) -> dict[str, bool]:
    """Public generic helper returning changed stages for two validated configs."""
    return schema.changed_stages(old, new)


@dataclass(frozen=True)
class ConfigValues:
    """Immutable, schema-validated configuration values."""

    schema: ConfigSchema
    values: dict[str, Any]

    def __post_init__(self) -> None:
        validated = self.schema.validate(self.values)
        object.__setattr__(self, "values", validated)

    @classmethod
    def defaults(cls, schema: ConfigSchema) -> "ConfigValues":
        return cls(schema=schema, values=schema.defaults())

    @classmethod
    def from_dict(cls, schema: ConfigSchema, data: Mapping[str, Any]) -> "ConfigValues":
        if not isinstance(data, Mapping):
            raise ConfigError(
                f"Config payload must be a JSON object, got {type(data).__name__}"
            )
        return cls(schema=schema, values=dict(data))

    @classmethod
    def from_partial(
        cls, schema: ConfigSchema, data: Mapping[str, Any]
    ) -> "ConfigValues":
        if not isinstance(data, Mapping):
            raise ConfigError(
                f"Config payload must be a JSON object, got {type(data).__name__}"
            )
        merged = schema.defaults()
        merged.update(data)
        return cls(schema=schema, values=merged)

    @classmethod
    def from_mapping(cls, schema: ConfigSchema, data: Mapping[str, Any]) -> "ConfigValues":
        return cls.from_dict(schema, data)

    def get(self, key: str) -> Any:
        if key not in self.schema.fields_by_key:
            raise ConfigError(f"Unknown config key: {key}")
        return self.values[key]

    def get_int(self, key: str) -> int:
        spec = self.schema.field(key)
        if spec.kind != "int":
            raise ConfigError(f"Config '{key}' is {spec.kind}, not int")
        return int(self.values[key])

    def get_float(self, key: str) -> float:
        spec = self.schema.field(key)
        if spec.kind != "float":
            raise ConfigError(f"Config '{key}' is {spec.kind}, not float")
        return float(self.values[key])

    def get_bool(self, key: str) -> bool:
        spec = self.schema.field(key)
        if spec.kind != "bool":
            raise ConfigError(f"Config '{key}' is {spec.kind}, not bool")
        return bool(self.values[key])

    def get_str(self, key: str) -> str:
        spec = self.schema.field(key)
        if spec.kind not in ("str", "enum"):
            raise ConfigError(f"Config '{key}' is {spec.kind}, not str")
        return str(self.values[key])

    def get_enum(self, key: str) -> str:
        spec = self.schema.field(key)
        if spec.kind != "enum":
            raise ConfigError(f"Config '{key}' is {spec.kind}, not enum")
        return str(self.values[key])

    def get_choice(self, key: str) -> str:
        return self.get_enum(key)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.values)

    def with_values(
        self,
        values: Optional[Mapping[str, Any]] = None,
        **updates: Any,
    ) -> "ConfigValues":
        merged = dict(self.values)
        if values is not None:
            if not isinstance(values, Mapping):
                raise ConfigError("Config updates must be a mapping")
            merged.update(values)
        merged.update(updates)
        return ConfigValues(schema=self.schema, values=merged)

    def replace(self, **changes: Any) -> "ConfigValues":
        return self.with_values(**changes)

    def __getattr__(self, name: str) -> Any:
        values = self.__dict__.get("values")
        if values is not None and name in values:
            return values[name]
        raise AttributeError(name)


def load_config_file(path: str | Path, schema: ConfigSchema) -> ConfigValues:
    """Load a JSON configuration, filling keys added after the file was saved."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Could not load config from {path}: {exc}") from exc
    return ConfigValues.from_partial(schema, raw)


def save_config_file(values: ConfigValues, path: str | Path) -> None:
    """Atomically write configuration values as formatted JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(values.to_dict(), indent=2), encoding="utf-8")
    tmp.replace(target)
