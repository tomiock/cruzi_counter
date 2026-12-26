@echo off
REM Build standalone Windows .exe for Cruzi Counter (run on Windows with Python 3.12+ or uv)
setlocal

echo === Setting up virtual environment ===
where uv >nul 2>&1
if %ERRORLEVEL%==0 (
    uv sync --python 3.12 --extra dev
    set PY=.venv\Scripts\python.exe
) else (
    python -m venv .venv
    .venv\Scripts\pip.exe install -e ".[dev]"
    set PY=.venv\Scripts\python.exe
)

echo === Building standalone Windows executable ===
%PY% -m PyInstaller --noconfirm --clean --windowed --onedir ^
    --name CruziCounter ^
    --paths src ^
    --collect-submodules skimage ^
    --collect-submodules scipy ^
    --exclude-module PySide6.QtWebEngineCore ^
    --exclude-module PySide6.QtWebEngineWidgets ^
    --exclude-module PySide6.QtPdf ^
    --exclude-module PySide6.Qt3DCore ^
    launcher.py

echo.
echo Build complete! Distribute the folder: dist\CruziCounter\CruziCounter.exe
pause
