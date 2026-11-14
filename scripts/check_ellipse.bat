@echo off
REM ============================================================================
REM check_ellipse - regression assertions over the two ellipse detection routes.
REM
REM Four assertions, see check_ellipse.py:
REM   1) standard route threading self-consistency (auto vs single thread, bit-equal)
REM   2) AAMED serial determinism (two runs, bit-equal)
REM   3) AAMED tiled determinism (SBM_AAMED_TILED_TRACE=1, two runs, bit-equal)
REM   4) golden signatures (scripts\ellipse_golden.txt, bit-equal; regen with --update
REM      after an intentional change or an OpenCV version switch, commit together)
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
    echo [ERROR] check_ellipse: no Python interpreter found. Set PYTHON_EXECUTABLE or put python on PATH.
    exit /b 1
)

set "STD_EXE=%REPO%\build\apps\ellipse\ellipse_bench.exe"
set "AAMED_EXE=%REPO%\build\apps\ellipse\aamed_bench.exe"
if not exist "%STD_EXE%" (
    echo [ERROR] check_ellipse: ellipse_bench exe not found: %STD_EXE%
    echo         Run scripts\build.bat first.
    exit /b 1
)
if not exist "%AAMED_EXE%" (
    echo [ERROR] check_ellipse: aamed_bench exe not found: %AAMED_EXE%
    echo         Run scripts\build.bat first.
    exit /b 1
)

REM bench exes load opencv dlls from their own directory; repo-root CWD keeps
REM the test image paths in the golden file valid
pushd "%REPO%"

"%PY%" "%SCRIPT_DIR%check_ellipse.py" ^
    --std-exe "%STD_EXE%" ^
    --aamed-exe "%AAMED_EXE%" ^
    --image test\case0\2.jpg ^
    --image test\case1\test.png ^
    --golden "%SCRIPT_DIR%ellipse_golden.txt" %*
set "EC=%errorlevel%"
popd
if not "%EC%"=="0" exit /b %EC%
exit /b 0
