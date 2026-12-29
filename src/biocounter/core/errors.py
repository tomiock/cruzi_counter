"""Public error hierarchy for the headless Biocounter engine."""

from __future__ import annotations


class BiocounterError(Exception):
    """Base class for domain errors raised by the engine."""


class ConfigError(BiocounterError, ValueError):
    """Invalid configuration payload or value."""


class InputError(BiocounterError, ValueError):
    """Invalid, missing or inconsistent input data."""


class ProfileContractError(BiocounterError, ValueError):
    """A profile or strategy violated a declared contract."""


class DatasetError(BiocounterError):
    """Invalid, missing or unsupported dataset content."""


class EvaluationError(BiocounterError):
    """Invalid evaluation inputs, options or matching."""


class StageError(BiocounterError):
    """A pipeline stage failed while processing a field."""

    def __init__(self, stage_id: str, message: str) -> None:
        self.stage_id = str(stage_id)
        super().__init__(message)
