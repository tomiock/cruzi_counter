# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onefile build specification for Biocounter (Windows).

Single source of truth used by `just build windows`, `scripts/build_windows.bat`,
and `.github/workflows/build-windows.yml`.

Design notes:
- Do NOT pass `--collect-submodules skimage` or `--collect-submodules scipy`:
  PyInstaller's built-in hooks already collect the lazy-loaded submodules used
  by `skimage.feature`, `skimage.measure`, `skimage.segmentation`, and `scipy`.
- Keep stdlib `unittest`, `pydoc`, `doctest`: `scipy._external.array_api_compat`
  clones `numpy`, which pulls `numpy.testing` and `scipy._lib._docscrape`.
- Keep `upx=False`: UPX-packed Windows `--onefile` binaries frequently trigger
  Windows Defender / SmartScreen false positives and add decompression overhead.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import zlib

import PyInstaller.archive.writers as _pyi_writers
import PyInstaller.building.api as _pyi_api
try:
    import pefile as _pefile
except ImportError:
    _pefile = None

ROOT = Path(SPECPATH).resolve().parent


def _disable_pefile_close_gc() -> None:
    """Skip redundant full-heap gc.collect() on every PE header scan.

    ponytail: pefile calls gc.collect() inside PE._close_data() right after
    explicitly closing its mmap, causing ~15-20s of GC pauses over PyInstaller's
    ModuleGraph on Windows. Scoped only to pefile's module attribute.
    """
    if _pefile is None or not hasattr(_pefile, "gc"):
        return

    class _NoopGc:
        @staticmethod
        def collect(*_args, **_kwargs) -> int:
            return 0

    _pefile.gc = _NoopGc


def _enable_parallel_carchive() -> None:
    """Compress onefile CArchive entries across all CPU cores (zlib releases the GIL).

    ponytail: hooks PyInstaller's CArchiveWriter to parallelize single-threaded
    zlib compression; falls back silently if upstream internals change.
    """
    workers = os.cpu_count() or 1
    if workers <= 1:
        return

    base_cls = _pyi_writers.CArchiveWriter
    if getattr(base_cls, "_biocounter_parallel", False):
        return
    if not hasattr(base_cls, "_write_file") or not hasattr(base_cls, "_COMPRESSION_LEVEL"):
        return

    non_file_typecodes = frozenset({"o", "d", "s", "s1", "s2", "m", "M", "n"})

    def _compress_file(src_name: str, level: int) -> tuple[int, bytes]:
        raw = Path(src_name).read_bytes()
        return len(raw), zlib.compress(raw, level=level)

    class _ParallelCArchiveWriter(base_cls):
        _biocounter_parallel = True

        def __init__(self, filename, entries, pylib_name):
            materialized = list(entries)
            level = self._COMPRESSION_LEVEL
            file_srcs = [
                src_name
                for _dest, src_name, compress, typecode in materialized
                if compress and typecode not in non_file_typecodes
            ]
            self._precompressed = {}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                self._precompressed = {
                    src_name: pool.submit(_compress_file, src_name, level)
                    for src_name in dict.fromkeys(file_srcs)
                }
                try:
                    super().__init__(filename, materialized, pylib_name)
                finally:
                    self._precompressed.clear()

        def _write_file(self, out_fp, src_name, dest_name, typecode, compress=False):
            if compress and src_name in self._precompressed:
                data_length, compressed = self._precompressed[src_name].result()
                data_offset = out_fp.tell()
                out_fp.write(compressed)
                return (data_offset, len(compressed), data_length, 1, typecode, dest_name)
            return super()._write_file(out_fp, src_name, dest_name, typecode, compress=compress)

    _pyi_writers.CArchiveWriter = _ParallelCArchiveWriter
    if hasattr(_pyi_api, "CArchiveWriter"):
        _pyi_api.CArchiveWriter = _ParallelCArchiveWriter

_disable_pefile_close_gc()
_enable_parallel_carchive()
# Binaries unconditionally collected by third-party hooks that Biocounter
# never uses (video codecs, software OpenGL, unused Qt plugins, unused Pillow
# image formats, TLS/SSL).
DROP_BINARY_SUBSTRINGS = (
    "opencv_videoio_ffmpeg",
    "opengl32sw.dll",
    "d3dcompiler_47.dll",
    "qt6pdf",
    "qt6quick",
    "qt6qml",
    "qt6network",
    "qt6opengl",
    "qt6sql",
    "qt6multimedia",
    "qt6virtualkeyboard",
    "qdirect2d.dll",
    "qminimal.dll",
    "plugins/imageformats/qpdf.dll",
    "plugins/imageformats/qwebp.dll",
    "plugins/imageformats/qtiff.dll",
    "plugins/imageformats/qtga.dll",
    "plugins/imageformats/qwbmp.dll",
    "plugins/imageformats/qicns.dll",
    "plugins/imageformats/qjpeg.dll",
    "plugins/imageformats/qgif.dll",
    "plugins/networkinformation/",
    "plugins/tls/",
    "plugins/generic/",
    "plugins/iconengines/",
    "pil/_avif",
    "pil/_webp",
    "pil/_imagingft",
    "pil/_imagingcms",
    "pil/_imagingtk",
    "libssl-",
    "_ssl.",
)

DROP_DATA_SUBSTRINGS = (
    "pyside6/translations/",
    "skimage/data/",
)

a = Analysis(
    [str(ROOT / "launcher.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=[],
    hiddenimports=[
        # Required by PySide6 enum operators when only PySide6-Essentials is installed
        # (upstream hook-PySide6 checks the metapackage name `PySide6`).
        "PySide6.support.deprecated",
        # Cython-level import inside `skimage.measure._pnpoly` missed by static AST scan.
        "skimage._shared.geometry",
    ],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Unused stdlib / dev / test tooling (keep unittest/pydoc/doctest for scipy/numpy).
        "tkinter",
        "_tkinter",
        "tcl",
        "tk",
        "test",
        "idlelib",
        "lib2to3",
        "pytest",
        "_pytest",
        "py",
        "pluggy",
        "pygments",
        "setuptools",
        "pkg_resources",
        "wheel",
        "pip",
        # Unused scientific / visualization packages.
        "matplotlib",
        "IPython",
        "jupyter",
        "notebook",
        "pandas",
        "imageio",
        "tifffile",
        "networkx",
        # Unused Qt modules (app uses QtCore, QtGui, QtWidgets, QtSvg only).
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtPdf",
        "PySide6.Qt3DCore",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtNetwork",
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtSql",
        "PySide6.QtTest",
        "PySide6.QtXml",
        "PySide6.QtDBus",
        "PySide6.QtPrintSupport",
        "PySide6.QtMultimedia",
        "PySide6.QtCharts",
        "PySide6.QtDesigner",
        # Unused SciPy subpackages (runtime needs ndimage + linalg/special/sparse/spatial/constants).
        "scipy.stats",
        "scipy.optimize",
        "scipy.signal",
        "scipy.integrate",
        "scipy.interpolate",
        "scipy.fft",
        "scipy.io",
        "scipy.odr",
        "scipy.cluster",
        "scipy.datasets",
        # Unused scikit-image subpackages (runtime uses peak_local_max, regionprops, watershed).
        "skimage.data",
        "skimage.io",
        "skimage.restoration",
        "skimage.registration",
        "skimage.metrics",
        "skimage.graph",
        "skimage.future",
        "skimage.color",
        "skimage.transform",
        # Unused Pillow codecs (app reads TIFF and writes PNG/JPEG).
        "PIL._avif",
        "PIL._webp",
        "PIL._imagingft",
        "PIL._imagingcms",
        "PIL._imagingtk",
        # PyInstaller appends "__main__" to self.excludes during Analysis; listing it
        # upfront keeps Analysis-00.toc cache checks stable across incremental builds.
        "__main__",
    ],
    noarchive=False,
    # optimize=1 strips __debug__ branches while preserving docstrings needed by numpy/scipy.
    optimize=1,
)


def _keep_binary(entry: tuple) -> bool:
    norm = entry[0].replace("\\", "/").lower()
    return not any(token in norm for token in DROP_BINARY_SUBSTRINGS)


def _keep_data(entry: tuple) -> bool:
    norm = entry[0].replace("\\", "/").lower()
    if any(token in norm for token in DROP_DATA_SUBSTRINGS):
        return False
    # Keep skimage/*.pyi stubs required at runtime by lazy_loader; drop all other .pyi stubs.
    if norm.endswith(".pyi") and not norm.startswith("skimage/"):
        return False
    return True


a.binaries = [b for b in a.binaries if _keep_binary(b)]
a.datas = [d for d in a.datas if _keep_data(d)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="Biocounter",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
