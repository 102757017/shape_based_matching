@echo off
REM ============================================================================
REM shape_based_matching - incremental build of a single CMake target.
REM
REM Usage:
REM   scripts\build_target.bat target [build-tree]
REM
REM   scripts\build_target.bat shape_based_matching_bench_json
REM   scripts\build_target.bat shape_based_matching_c build\vs\x64-Debug
REM
REM Build tree defaults to build\ - same as build.bat. Pass another configured
REM tree - a directory containing CMakeCache.txt - to build there instead, e.g.
REM the Visual Studio CMakeSettings tree build\vs\x64-Debug.
REM VS/cmake/ninja are auto-located via vswhere, same as build.bat.
REM ASCII-only on purpose (see configure.bat header).
REM ============================================================================
setlocal

set "TARGET=%~1"
if "%TARGET%"=="" (
    echo [ERROR] usage: build_target.bat ^<target^> [build-tree]
    exit /b 1
)
set "TREE=%~dp0..\build"
if not "%~2"=="" set "TREE=%~2"
if not exist "%TREE%\CMakeCache.txt" (
    echo [ERROR] not a configured build tree - no CMakeCache.txt in %TREE%
    echo         Run scripts\configure.bat first, or pass a tree as the 2nd argument.
    exit /b 1
)

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" set "VSWHERE=%ProgramFiles%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo [ERROR] vswhere.exe not found.
    exit /b 1
)
set "VSINSTALL="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%i"
if not defined VSINSTALL (
    echo [ERROR] No Visual Studio install found.
    exit /b 1
)
call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CMAKE=%VSINSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "PATH=%VSINSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"

"%CMAKE%" --build "%TREE%" --target %TARGET% --config Release
if errorlevel 1 exit /b 1
echo [DONE] target %TARGET% built in %TREE%
