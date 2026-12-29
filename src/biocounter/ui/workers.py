"""Background QThread workers for batch analysis and Excel export."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable, Iterable, Optional

from PySide6.QtCore import QThread, Signal

from ..core.api import (
    BatchProgress,
    ConfigValues,
    ImageSet,
    run_batch,
)
from ..review.api import (
    ReviewedField,
    ReviewProfile,
    ReviewService,
    ReviewState,
    SessionData,
    export_to_excel,
)


class BatchWorker(QThread):
    """Runs CPU detection over a discovered folder in a background thread."""

    progress = Signal(int, int, str)
    finished_session = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        root_dir: Path,
        config: ConfigValues,
        *,
        profile: ReviewProfile,
        discover_fn: Callable[[Path], Iterable[ImageSet]],
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.config = copy.deepcopy(config)
        self._profile = profile
        self._discover_fn = discover_fn
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            image_sets = list(self._discover_fn(self.root_dir))
            if not image_sets:
                self.failed.emit(
                    f"No matched image sets found under:\n{self.root_dir}"
                )
                return

            def _progress(event: BatchProgress) -> None:
                self.progress.emit(event.done, event.total, event.sample_id)

            batch = run_batch(
                image_sets,
                self._profile,
                self.config,
                progress_cb=_progress,
                cancel_check=lambda: self._cancelled,
            )
            if not batch.results and not batch.errors and not batch.cancelled:
                self.failed.emit(
                    f"No matched image sets found under:\n{self.root_dir}"
                )
                return
            session = SessionData(
                root_dir=str(self.root_dir),
                config=self.config,
                results=[
                    ReviewedField(
                        result=item,
                        review_state=ReviewState.from_unreviewed(
                            self._profile, item.targets
                        ),
                    )
                    for item in batch.results
                ],
                errors=[
                    (err.sample_id, err.message) for err in batch.errors
                ],
                cancelled=batch.cancelled,
            )
            self.finished_session.emit(session)
        except Exception as exc:
            self.failed.emit(str(exc))


class ExcelExportWorker(QThread):
    """Exports Excel workbooks (including optional overlay images) off the UI thread."""

    finished_export = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        results: list[ReviewedField],
        output_path: Path,
        embed_images: bool,
        config: Optional[ConfigValues] = None,
        *,
        profile: ReviewProfile,
    ) -> None:
        super().__init__()
        self.results = results
        self.output_path = Path(output_path)
        self.embed_images = embed_images
        self.config = copy.deepcopy(config) if config is not None else None
        self._profile = profile

    def run(self) -> None:
        try:
            service = ReviewService(self._profile, self.config)
            for result in self.results:
                state = result.review_state
                if state is not None and state.pending_edits:
                    service.recalculate(result, blocked=False)
            out = export_to_excel(
                self.results,
                self.output_path,
                profile=self._profile,
                embed_images=self.embed_images,
            )
            self.finished_export.emit(str(out))
        except Exception as exc:
            self.failed.emit(str(exc))
