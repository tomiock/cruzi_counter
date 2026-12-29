"""Protocols implemented by profile-specific data adapters and legacy codecs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Protocol

from .models import DatasetDraft, DatasetManifest, SolutionRecord


class DataAdapter(Protocol):
    adapter_id: str

    def can_handle(self, source: Path | None) -> bool:
        ...

    def build_draft(self, source: Path | None, *, profile: Any) -> DatasetDraft:
        ...


class LegacyDataCodec(Protocol):
    codec_id: str

    def can_handle(self, raw: Mapping[str, Any], *, path: Path) -> bool:
        ...

    def upgrade_v1_solution(
        self, raw: Mapping[str, Any], *, path: Path
    ) -> SolutionRecord:
        ...

    def upgrade_v1_manifest(
        self, raw: Mapping[str, Any], *, root: Path
    ) -> DatasetManifest:
        ...
