@echo off
REM Build standalone Windows .exe for Biocounter (run on Windows with Python 3.12+ or uv)
setlocal

echo === Building standalone Windows one-file executable ===
where uv >nul 2>&1
if %ERRORLEVEL%==0 (
    set UV_PROJECT_ENVIRONMENT=.venv-build
    uv sync --frozen --no-dev --extra build --extra gui
    if %ERRORLEVEL% NEQ 0 goto :fail
    .venv-build\Scripts\python.exe -m PyInstaller --noconfirm --clean packaging/Biocounter.spec
) else (
    python -m venv .venv
    .venv\Scripts\pip.exe install -e ".[build,gui]"
    .venv\Scripts\python.exe -m PyInstaller --noconfirm --clean packaging/Biocounter.spec
)
:fail
if %ERRORLEVEL% NEQ 0 (
    echo Build failed!
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo Build complete! Distribute: dist\Biocounter.exe
pause
