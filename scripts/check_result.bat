@echo off
REM ============================================================================
REM check_result - semantic regression check over bench_json - needs python.
REM
REM Two assertions, see check_result.py:
REM   1) mode equivalence - default vs fast with SBM_SKIP_FINE_LEVEL=1 + SBM_ICP_SCENE_ROI=1
REM   2) scene-shift staleness - shifted scene => refined position must shift too
REM
REM ASCII-only on purpose (see configure.bat header). Exits non-zero on failure.
REM ============================================================================
setlocal
set "SCRIPT_DIR=%~dp0"
set "REPO=%SCRIPT_DIR%.."

REM load per-machine settings (for PYTHON_EXECUTABLE), same pattern as check_abi.bat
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
    echo [ERROR] check_result: no Python interpreter found. Set PYTHON_EXECUTABLE or put python on PATH.
    exit /b 1
)

set "BENCH=%REPO%\build\apps\matching\shape_based_matching_bench_json.exe"
if not exist "%BENCH%" (
    echo [ERROR] check_result: bench exe not found: %BENCH%
    echo         Run scripts\build.bat first.
    exit /b 1
)

set "LOGDIR=%TEMP%\sbm_check_result"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

REM bench paths are CWD-relative, so run from the repo root
pushd "%REPO%"

"%BENCH%" --config bench\bench.json --repeat 1 --warmup 1 > "%LOGDIR%\default.log" 2>&1
if errorlevel 1 (
    popd
    echo [ERROR] check_result: default run failed, see %LOGDIR%\default.log
    exit /b 1
)

set "SBM_SKIP_FINE_LEVEL=1"
set "SBM_ICP_SCENE_ROI=1"
"%BENCH%" --config bench\bench.json --repeat 1 --warmup 1 > "%LOGDIR%\fast.log" 2>&1
if errorlevel 1 (
    popd
    echo [ERROR] check_result: fast run failed, see %LOGDIR%\fast.log
    exit /b 1
)
set "SBM_SKIP_FINE_LEVEL="
set "SBM_ICP_SCENE_ROI="

"%BENCH%" --config bench\bench.json --repeat 1 --warmup 1 --shift 64 48 > "%LOGDIR%\shift.log" 2>&1
if errorlevel 1 (
    popd
    echo [ERROR] check_result: shifted run failed, see %LOGDIR%\shift.log
    exit /b 1
)

REM case1 pair: mode equivalence on a second, smaller case (c1 uses 1-degree templates)
"%BENCH%" --config bench\bench_c1.json --repeat 1 --warmup 1 > "%LOGDIR%\c1_default.log" 2>&1
if errorlevel 1 (
    popd
    echo [ERROR] check_result: case1 default run failed, see %LOGDIR%\c1_default.log
    exit /b 1
)
set "SBM_SKIP_FINE_LEVEL=1"
set "SBM_ICP_SCENE_ROI=1"
"%BENCH%" --config bench\bench_c1.json --repeat 1 --warmup 1 > "%LOGDIR%\c1_fast.log" 2>&1
if errorlevel 1 (
    popd
    echo [ERROR] check_result: case1 fast run failed, see %LOGDIR%\c1_fast.log
    exit /b 1
)
set "SBM_SKIP_FINE_LEVEL="
set "SBM_ICP_SCENE_ROI="

REM python binding smoke: the built .pyd must import, load templates and match
"%PY%" "%SCRIPT_DIR%check_pybind.py" > "%LOGDIR%\pybind.log" 2>&1
if errorlevel 1 (
    popd
    echo [ERROR] check_result: python binding smoke failed, see %LOGDIR%\pybind.log
    type "%LOGDIR%\pybind.log"
    exit /b 1
)

popd

REM Quote %PY%: it may be a full path containing spaces (or "py -3").
REM shift 64x48 keeps the case3 target bbox inside the padded frame (bottom would clip at +64).
"%PY%" "%SCRIPT_DIR%check_result.py" "%LOGDIR%\default.log" "%LOGDIR%\fast.log" "%LOGDIR%\shift.log" --shift 64 48 --pair case1 "%LOGDIR%\c1_default.log" "%LOGDIR%\c1_fast.log"
exit /b %errorlevel%
