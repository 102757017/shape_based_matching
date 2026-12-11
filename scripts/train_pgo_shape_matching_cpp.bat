@echo off
REM ============================================================================
REM MSVC PGO training for shape_match_bench. ASCII-only on purpose.
REM Three steps: TRAIN build -> run bench on real workload -> USE build.
REM Run scripts\configure.bat once first so CMakeCache.txt exists.
REM ============================================================================
setlocal

set "SCRIPT_DIR=%~dp0"
set "ROOT=%SCRIPT_DIR%.."
set "BUILD_DIR=%ROOT%\build"
set "EXE=%BUILD_DIR%\bin\shape_match_bench.exe"
set "SM_DIR=%ROOT%\src\ShapeMatchingCpp"
set "OUT=%ROOT%\results\bench\shape_matching_cpp_pgo"

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" set "VSWHERE=%ProgramFiles%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSINSTALL="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%i"
if not defined VSINSTALL (
    echo [ERROR] No Visual Studio with C++ tools found.
    exit /b 1
)
call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CMAKE=%VSINSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "PATH=%VSINSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"

REM --- Step 1: instrumented build ---
echo [1/3] configuring SM_PGO=TRAIN ...
"%CMAKE%" -S "%ROOT%" -B "%BUILD_DIR%" -DSM_PGO=TRAIN
if errorlevel 1 goto :fail
"%CMAKE%" --build "%BUILD_DIR%" --target shape_match_bench --config Release
if errorlevel 1 goto :fail
if not exist "%EXE%" (
    echo [ERROR] bench exe not found: %EXE%
    goto :fail
)

REM --- Step 2: training run (representative workload) ---
echo [2/3] running instrumented bench to produce .pgc ...
if not exist "%OUT%" mkdir "%OUT%"
"%EXE%" --template "%SM_DIR%\data\model.bmp" --testdir "%SM_DIR%\data\test" --out "%OUT%" --no-viz
if errorlevel 1 goto :fail
set "PGC_FOUND="
for %%f in ("%BUILD_DIR%\bin\*.pgc") do set "PGC_FOUND=%%f"
if not defined PGC_FOUND (
    echo [WARNING] no .pgc under %BUILD_DIR%\bin - PGO training may have no data.
)

REM --- Step 3: PGO optimized build ---
echo [3/3] configuring SM_PGO=USE and rebuilding ...
"%CMAKE%" -S "%ROOT%" -B "%BUILD_DIR%" -DSM_PGO=USE
if errorlevel 1 goto :fail
"%CMAKE%" --build "%BUILD_DIR%" --target shape_match_bench --config Release
if errorlevel 1 goto :fail

echo [PASS] PGO optimized bench built: %EXE%
echo         run scripts\bench_shape_matching_cpp.bat to compare timings.
exit /b 0

:fail
echo [FAIL] PGO training failed.
exit /b 1
