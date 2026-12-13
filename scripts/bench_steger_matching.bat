@echo off
REM ============================================================================
REM StegerMatching benchmark runner. ASCII-only on purpose.
REM Inputs are pinned to the vendored data, outputs go to results/bench/<variant>.
REM No dependency on the current working directory.
REM The benchmark prints UTF-8 (MSVC /utf-8), so switch the console to 65001
REM while it runs and restore the caller's code page afterwards.
REM ============================================================================
setlocal
for /f "tokens=2 delims=:" %%P in ('chcp') do set "OLD_CP=%%P"
set "OLD_CP=%OLD_CP: =%"
chcp 65001 >nul

set "SCRIPT_DIR=%~dp0"
set "ROOT=%SCRIPT_DIR%.."
set "SM_DIR=%ROOT%\src\StegerMatching"
set "EXE=%ROOT%\build\bin\steger_match_bench.exe"
set "OUT=%ROOT%\results\bench\steger_matching"

if not exist "%EXE%" (
    echo [ERROR] bench executable not found: %EXE%
    echo          run scripts\build.bat first
    goto :fail
)
if not exist "%OUT%" mkdir "%OUT%"

"%EXE%" --template "%SM_DIR%\data\model.bmp" --testdir "%SM_DIR%\data\test" --out "%OUT%" --no-viz %*
if errorlevel 1 goto :fail

echo [PASS] StegerMatching bench done: %OUT%\benchmark.csv
chcp %OLD_CP% >nul
exit /b 0

:fail
chcp %OLD_CP% >nul
exit /b 1
