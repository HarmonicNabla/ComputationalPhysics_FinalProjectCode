@echo off
REM ============================================================================
REM Full End-to-End Pipeline Runner (Windows)
REM ============================================================================
REM Runs the entire audited simulation pipeline from scratch:
REM   1. Environment & dependency check (python, gcc [MinGW-w64], ffmpeg)
REM   2. Standalone 8-test verification suite (validate.py)
REM   3. Three independent globular-cluster merger seeds (42, 44, 46)
REM   4. 3D SPH star-collision replays (N = 7,500 pts/star) for seed 46
REM   5. Full-HD 1080p 3D movie with embedded SPH collision pop-ups
REM
REM Prerequisites on Windows:
REM   - Python 3.10+ with: pip install numpy scipy matplotlib pillow
REM   - GCC with OpenMP (e.g. MSYS2 / MinGW-w64) on PATH
REM   - FFmpeg on PATH
REM
REM Usage:
REM   Double-click run_all.bat  OR  run from Command Prompt: run_all.bat
REM ============================================================================
setlocal EnableDelayedExpansion

cd /d "%~dp0"

echo ======================================================================
echo  Globular Cluster Merger + 3D SPH Collision Pipeline (Windows)
echo ======================================================================

echo [1/5] Checking dependencies...
set "PYTHON_CMD="
where python >nul 2>&1 && set "PYTHON_CMD=python"
if not defined PYTHON_CMD (
    where py >nul 2>&1 && set "PYTHON_CMD=py -3"
)
if not defined PYTHON_CMD (
    echo ERROR: Python 3 not found on PATH.
    exit /b 1
)

where gcc >nul 2>&1
if errorlevel 1 (
    echo ERROR: 'gcc' not found on PATH ^(install MinGW-w64 / MSYS2^).
    exit /b 1
)

where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo ERROR: 'ffmpeg' not found on PATH.
    exit /b 1
)

%PYTHON_CMD% -c "import numpy, scipy, matplotlib, PIL" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Missing Python packages. Install with:
    echo   pip install numpy scipy matplotlib pillow
    exit /b 1
)
echo   All required tools and Python packages found.

echo.
echo [2/5] Running standalone verification suite ^(validate.py^)...
%PYTHON_CMD% -u validate.py
if errorlevel 1 exit /b 1

echo.
echo [3/5] Running three independent cluster merger seeds ^(42, 44, 46^)...
%PYTHON_CMD% -u simulate.py config_seed42.txt --cluster-only
if errorlevel 1 exit /b 1
%PYTHON_CMD% -u simulate.py config_seed44.txt --cluster-only
if errorlevel 1 exit /b 1
%PYTHON_CMD% -u simulate.py config_seed46.txt --cluster-only
if errorlevel 1 exit /b 1

echo.
echo [4/5] Replaying all detected seed-46 collisions in 3D SPH ^(N = 7,500^)...
%PYTHON_CMD% -u simulate.py config_seed46.txt --replay-only
if errorlevel 1 exit /b 1

echo.
echo [5/5] Rendering Full-HD 1080p 3D movie with embedded SPH pop-ups...
%PYTHON_CMD% -u make_movie.py m30_seed46 --max-popups 10
if errorlevel 1 exit /b 1

echo.
echo ======================================================================
echo  Pipeline complete!
echo    Data outputs : %~dp0output\
echo    Final movie  : %~dp0output\movie_m30_seed46.mp4
echo ======================================================================
endlocal
