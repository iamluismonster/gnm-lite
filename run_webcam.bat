@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if exist "webcam_config.bat" call "webcam_config.bat"
if "%GNM_DEVICE%"=="" set "GNM_DEVICE=auto"

set "PORT=%~1"
if "%PORT%"=="" set "PORT=%GNM_PORT%"
if "%PORT%"=="" set "PORT=8000"

if not exist ".venv\Scripts\uvicorn.exe" goto :missing_setup
if not exist "predict.py" goto :missing_setup
if not exist "landmarks.onnx" goto :missing_setup

echo Starting GNM v4 Lite Webcam Tracker on http://127.0.0.1:%PORT% (GNM_DEVICE=%GNM_DEVICE%)
echo Press Ctrl+C to stop.
".venv\Scripts\uvicorn.exe" web.server:app --host 127.0.0.1 --port %PORT%
if errorlevel 1 (
    echo [ERROR] Server exited with code %errorlevel%.
    exit /b %errorlevel%
)
exit /b 0

:missing_setup
echo [ERROR] Missing .venv or downloaded sayakaaiart/gnm-v4-lite model files.
echo Run "configure.bat" first to download required models and set up .venv.
exit /b 1
