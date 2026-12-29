"""GUI composition root for Biocounter desktop application."""

from __future__ import annotations

from pathlib import Path
import sys

from PySide6.QtWidgets import QApplication

from ..ui.gui import BiocounterMainWindow
from .registry import discover_image_sets, get_profile


def main() -> None:
    app = QApplication(sys.argv)
    profile = get_profile()
    initial_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    win = BiocounterMainWindow(
        initial_dir=initial_dir,
        profile=profile,
        discover_fn=lambda root: discover_image_sets(
            root, profile_id=profile.profile_id
        ),
    )
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
