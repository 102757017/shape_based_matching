@echo off
REM ============================================================================
REM check_gradients - gradient-level bit-exactness regression over the pybind
REM bindings, needs python + numpy. Compares Detector.dx_/dy_ between two match
REM modes (default: default vs fast); catches fusion-chain deviations that the
REM pose-level check (check_result.bat) cannot see. See check_gradients.py and
REM docs/agents/fusion-internals.md.
REM
REM ASCII-only on purpose (see configure.bat header). Exits non-zero on failure.
REM ============================================================================
setlocal
set "SCRIPT_DIR=%~dp0"
set "REPO=%SCRIPT_DIR%.."

REM load per-machine settings (for PYTHON_EXECUTABLE), same pattern as check_result.bat
if exist "%SCRIPT_DIR%configure.local.bat" call "%SCRIPT_DIR%configure.local.bat"

set "PY="
if defined PYTHON_EXECUTABLE set "PY=%PYTHON_EXECUTABLE%"
if not defined PY (
    where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo [ERROR] check_gradients: no Python interpreter found. Set PYTHON_EXECUTABLE or put python on PATH.
    exit /b 1
)

if not exist "%REPO%\build\bindings\python" (
    echo [ERROR] check_gradients: pybind module not built. Run scripts\build.bat first.
    exit /b 1
)

REM bench paths are CWD-relative, so run from the repo root; args pass through
pushd "%REPO%"
"%PY%" "%SCRIPT_DIR%check_gradients.py" %*
set "RC=%errorlevel%"
popd
exit /b %RC%
