"""Generic review contracts shared by review state, policies, and profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, runtime_checkable

from ..core.api import (
    ClassSpec,
    ConfigValues,
    HostObject,
    OverlayLabels,
    OverlayStyle,
    Profile,
    TargetObject,
)

# Forward-declared placeholder for the schema-3 reviewed field; a concrete
# ReviewedField type arrives with the session/export phases.
ReviewedField = Any


@runtime_checkable
class ReviewPolicy(Protocol):
    """Profile-owned business rules used by generic review operations."""

    def prepare_merged_host(
        self,
        candidate: HostObject,
        labels: Any,
        field: ReviewedField,
        config: ConfigValues,
    ) -> Optional[HostObject]:
        ...

    def validate_drawn_host(
        self,
        host: HostObject,
        field: ReviewedField,
        config: ConfigValues,
    ) -> bool:
        ...

    def can_assign_host(
        self,
        host: HostObject,
        target: TargetObject,
        field: ReviewedField,
        config: ConfigValues,
    ) -> bool:
        ...

    def count_exclusion_reason(
        self,
        target: TargetObject,
        host: Optional[HostObject],
        field: ReviewedField,
        config: ConfigValues,
    ) -> Optional[str]:
        ...


@dataclass(frozen=True)
class OverlaySpec:
    """Overlay style and label callbacks owned by one profile."""

    style: OverlayStyle
    labels: OverlayLabels


@dataclass(frozen=True)
class UiMetadata:
    """Profile-owned presentation values consumed by review export/UI."""

    overlay: OverlaySpec
    branding: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CellStyle:
    """Renderer-independent cell style for the Excel export hooks."""

    font_name: str = "Calibri"
    font_size: float = 11
    bold: bool = False
    font_color: str = "000000"
    fill_color: Optional[str] = None
    border_style: Optional[str] = None
    border_color: Optional[str] = None
    horizontal: Optional[str] = None
    vertical: Optional[str] = None
    number_format: Optional[str] = None


@dataclass(frozen=True)
class ExcelImage:
    """Encoded PNG image ready to be anchored on a worksheet."""

    png: bytes
    width_px: int
    height_px: int


class SheetWriter(Protocol):
    """Generic worksheet operations used by profile export hooks."""

    def write(
        self,
        row: int,
        col: int,
        value: Any,
        *,
        style: Optional[CellStyle] = None,
    ) -> None:
        ...

    def write_formula(
        self,
        row: int,
        col: int,
        formula: str,
        *,
        style: Optional[CellStyle] = None,
    ) -> None:
        ...

    def merge(self, r1: int, c1: int, r2: int, c2: int) -> None:
        ...

    def set_column_width(self, col: int, width: float) -> None:
        ...

    def set_row_height(self, row: int, height: float) -> None:
        ...

    def add_image(self, row: int, col: int, image: ExcelImage) -> None:
        ...


class WorkbookWriter(Protocol):
    """Minimal workbook writer contract; concrete openpyxl lives in review.export."""

    def add_sheet(self, name: str, *, active: bool = False) -> SheetWriter:
        ...


@dataclass(frozen=True)
class ExcelExportItem:
    """One reviewed field prepared for export, with optional rendered images."""

    field: Any
    metadata: Mapping[str, Any]
    stats: Any
    original_image: Optional[ExcelImage] = None
    overlay_image: Optional[ExcelImage] = None

    @property
    def field_label(self) -> str:
        value = self.metadata.get("field_label")
        if value is None:
            value = getattr(self.field, "field_label", "")
        return str(value)

    @property
    def field_number(self) -> Any:
        value = self.metadata.get("field_number")
        if value is None:
            value = getattr(self.field, "field_number", 0)
        return value


@dataclass(frozen=True)
class ExcelExportGroup:
    """Ordered group of fields exported to one detail worksheet."""

    key: str
    sheet_name: str
    items: tuple[ExcelExportItem, ...]
    last_col: int
    total_col: int
    last_letter: str
    total_letter: str


@dataclass(frozen=True)
class ExcelExportContext:
    """Run-wide export settings passed to profile hooks."""

    profile: "ReviewProfile"
    spec: "ExcelSpec"
    embed_images: bool
    image_width_px: int


SummaryHook = Callable[
    [SheetWriter, ExcelExportContext, Sequence[ExcelExportGroup]], None
]
DetailHook = Callable[
    [SheetWriter, ExcelExportContext, str, Sequence[ExcelExportItem]], None
]


@dataclass(frozen=True)
class ExcelSpec:
    """Profile-owned Excel grouping, ordering, branding and layout hooks."""

    summary_sheet_name: str
    group_key: str
    sort_keys: tuple[str, ...]
    brand_strings: Mapping[str, str]
    summary_hook: SummaryHook
    detail_hook: DetailHook


@runtime_checkable
class ReviewProfile(Profile, Protocol):
    """Core profile extended with review policy, export and UI metadata."""

    review_policy: ReviewPolicy
    excel_spec: ExcelSpec
    ui: UiMetadata
    legacy_sessions: tuple[Any, ...]


def class_spec_for(profile: ReviewProfile, class_id: str) -> ClassSpec:
    """Return the declared class spec or raise a clear ValueError."""
    for spec in profile.classes:
        if spec.id == class_id:
            return spec
    raise ValueError(f"Unknown target class: {class_id}")


def column_letter(index: int) -> str:
    """Convert a 1-based column index to its spreadsheet letters."""
    if index < 1:
        raise ValueError("column index must be >= 1")
    letters: list[str] = []
    value = int(index)
    while value > 0:
        value, remainder = divmod(value - 1, 26)
        letters.append(chr(ord("A") + remainder))
    return "".join(reversed(letters))
