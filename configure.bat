@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

set "MODE="
set "PORT=8000"
set "CHECK_ONLY=0"
set "FORCE_DOWNLOAD=0"
set "NO_LAUNCH=0"

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--help" goto :show_help
if /I "%~1"=="-h" goto :show_help
if /I "%~1"=="--check" (
    set "CHECK_ONLY=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--cuda" (
    set "MODE=cuda"
    shift
    goto :parse_args
)
if /I "%~1"=="--dml" (
    set "MODE=dml"
    shift
    goto :parse_args
)
if /I "%~1"=="--cpu" (
    set "MODE=cpu"
    shift
    goto :parse_args
)
if /I "%~1"=="--force-download" (
    set "FORCE_DOWNLOAD=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--no-launch" (
    set "NO_LAUNCH=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--port" (
    if "%~2"=="" (
        echo [ERROR] --port requires a port number.
        exit /b 1
    )
    set "PORT=%~2"
    shift
    shift
    goto :parse_args
)
echo [ERROR] Unknown option: %~1
echo Run "configure.bat --help" for usage.
exit /b 1

:show_help
echo GNM v4 Lite Webcam Tracker Configurator
echo.
echo Usage:
echo   configure.bat                     Interactive setup wizard
echo   configure.bat --check             Verify environment, models, and GPU/CPU backend
echo   configure.bat --cuda [--port N]   Non-interactive NVIDIA CUDA GPU setup
echo   configure.bat --dml  [--port N]   Non-interactive Windows DirectML GPU setup
echo   configure.bat --cpu  [--port N]   Non-interactive CPU-only setup
echo.
echo Options:
echo   --port ^<N^>          Default server port (default: 8000)
echo   --force-download    Re-download sayakaaiart/gnm-v4-lite assets from Hugging Face
echo   --no-launch         Do not prompt to launch the webcam tracker after setup
echo   -h, --help          Show this help message
exit /b 0

:args_done
if "%CHECK_ONLY%"=="1" goto :run_check

echo ============================================================
echo   GNM v4 Lite Webcam Tracker - Configurator
echo ============================================================
echo.

if not "%MODE%"=="" goto :mode_ready

set "HAS_NVIDIA=0"
where nvidia-smi >nul 2>&1
if not errorlevel 1 (
    nvidia-smi >nul 2>&1
    if not errorlevel 1 set "HAS_NVIDIA=1"
)

echo Select inference backend:
if "%HAS_NVIDIA%"=="1" (
    echo   [1] NVIDIA CUDA GPU - landmarks_fp16.onnx [Recommended - NVIDIA GPU detected]
) else (
    echo   [1] NVIDIA CUDA GPU - landmarks_fp16.onnx
)
echo   [2] Windows DirectML GPU ^(AMD / Intel / NVIDIA^) - landmarks_fp16.onnx
echo   [3] CPU Only - landmarks.onnx ^(smallest download^)
echo.
set "CHOICE="
set /p "CHOICE=Enter choice [1/2/3] (default 1): "
if "%CHOICE%"=="" set "CHOICE=1"
if "%CHOICE%"=="1" set "MODE=cuda"
if "%CHOICE%"=="2" set "MODE=dml"
if "%CHOICE%"=="3" set "MODE=cpu"
if "%MODE%"=="" (
    echo [ERROR] Invalid selection: %CHOICE%
    exit /b 1
)

set "PORT_INPUT="
set /p "PORT_INPUT=Default server port (Enter for 8000): "
if not "%PORT_INPUT%"=="" set "PORT=%PORT_INPUT%"

:mode_ready
if /I "%MODE%"=="cuda" set "GNM_DEVICE=auto"
if /I "%MODE%"=="dml" set "GNM_DEVICE=dml"
if /I "%MODE%"=="cpu" set "GNM_DEVICE=cpu"

echo.
echo Mode   : %MODE% ^(GNM_DEVICE=%GNM_DEVICE%^)
echo Port   : %PORT%
echo.

set "HAS_UV=0"
where uv >nul 2>&1
if not errorlevel 1 set "HAS_UV=1"

if not exist ".venv\Scripts\python.exe" (
    echo [1/5] Creating Python 3.11 virtual environment ^(.venv^)...
    if "%HAS_UV%"=="1" (
        uv venv .venv --python 3.11
        if errorlevel 1 goto :venv_fallback
        goto :venv_ready
    )
    :venv_fallback
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3.11 -m venv .venv
        if not errorlevel 1 goto :venv_ready
    )
    where python >nul 2>&1
    if not errorlevel 1 (
        python -m venv .venv
        if not errorlevel 1 goto :venv_ready
    )
    echo [ERROR] Python 3.11+ was not found. Install Python 3.11 from https://www.python.org/downloads/
    echo         or install uv from https://docs.astral.sh/uv/ and re-run configure.bat.
    exit /b 1
) else (
    echo [1/5] Using existing .venv virtual environment.
)

:venv_ready
set "VENV_PY=.venv\Scripts\python.exe"

echo [2/5] Checking Hugging Face download client...
"%VENV_PY%" -c "import huggingface_hub" >nul 2>&1
if errorlevel 1 (
    call :pip_install huggingface_hub
    if errorlevel 1 exit /b 1
)

echo [3/5] Checking sayakaaiart/gnm-v4-lite assets...
set "NEED_DOWNLOAD=%FORCE_DOWNLOAD%"
for %%F in (predict.py refine.py requirements.txt config.json example.jpg) do (
    if not exist "%%F" set "NEED_DOWNLOAD=1"
)
for %%B in (face_detector.onnx geometry.npz params.onnx landmarks.onnx) do (
    if not exist "%%B" (
        set "NEED_DOWNLOAD=1"
    ) else (
        for %%S in ("%%B") do if %%~zS LSS 100000 set "NEED_DOWNLOAD=1"
    )
)
if /I not "%MODE%"=="cpu" (
    if not exist "landmarks_fp16.onnx" (
        set "NEED_DOWNLOAD=1"
    ) else (
        for %%S in ("landmarks_fp16.onnx") do if %%~zS LSS 100000 set "NEED_DOWNLOAD=1"
    )
)

if "%NEED_DOWNLOAD%"=="1" (
    echo Downloading sayakaaiart/gnm-v4-lite from Hugging Face into "%CD%"...
    if /I "%MODE%"=="cpu" (
        "%VENV_PY%" -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='sayakaaiart/gnm-v4-lite', local_dir='.', ignore_patterns=['README.md', 'README.ja.md', '.gitattributes', 'LICENSE', 'preview.jpg', 'landmarks_fp16.onnx'])"
    ) else (
        "%VENV_PY%" -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='sayakaaiart/gnm-v4-lite', local_dir='.', ignore_patterns=['README.md', 'README.ja.md', '.gitattributes', 'LICENSE', 'preview.jpg'])"
    )
    if errorlevel 1 (
        echo [ERROR] Failed to download sayakaaiart/gnm-v4-lite from Hugging Face.
        exit /b 1
    )
) else (
    echo All required upstream files and model binaries are present.
)

echo [4/5] Installing core and web dependencies...
call :pip_install -r requirements.txt -r requirements-web.txt
if errorlevel 1 exit /b 1

echo [5/5] Installing ONNX Runtime backend ^(%MODE%^)...
call :pip_uninstall onnxruntime onnxruntime-gpu onnxruntime-directml >nul 2>&1
if /I "%MODE%"=="cuda" (
    call :pip_install -r requirements-gpu.txt
) else if /I "%MODE%"=="dml" (
    call :pip_install "onnxruntime-directml>=1.17"
) else (
    call :pip_install "onnxruntime>=1.17"
)
if errorlevel 1 exit /b 1

> "webcam_config.bat" (
    echo @echo off
    echo set "GNM_DEVICE=%GNM_DEVICE%"
    echo set "GNM_PORT=%PORT%"
)

echo.
echo Verifying FastEstimator initialization...
"%VENV_PY%" -c "import os; from web.fast_estimator import FastEstimator; e = FastEstimator(refine=True, device=os.environ['GNM_DEVICE']); print('Active Provider:', e.active_provider, '| Model:', e.landmark_model)"
if errorlevel 1 (
    echo [ERROR] Verification failed. Check the error output above.
    exit /b 1
)

echo.
echo Configuration complete! Saved settings to webcam_config.bat.
if "%NO_LAUNCH%"=="1" exit /b 0

set "LAUNCH="
set /p "LAUNCH=Launch webcam tracker now? [Y/n]: "
if /I "%LAUNCH%"=="n" exit /b 0
call "run_webcam.bat" "%PORT%"
exit /b %errorlevel%

:run_check
set "STATUS=0"
echo Checking GNM v4 Lite installation in "%CD%"...
if not exist ".venv\Scripts\python.exe" (
    echo [MISSING] .venv\Scripts\python.exe
    set "STATUS=1"
) else (
    echo [OK] .venv\Scripts\python.exe
)
if not exist ".venv\Scripts\uvicorn.exe" (
    echo [MISSING] .venv\Scripts\uvicorn.exe
    set "STATUS=1"
) else (
    echo [OK] .venv\Scripts\uvicorn.exe
)
for %%F in (predict.py refine.py requirements.txt config.json example.jpg web\server.py web\fast_estimator.py web\stabilizer.py) do (
    if not exist "%%F" (
        echo [MISSING] %%F
        set "STATUS=1"
    ) else (
        echo [OK] %%F
    )
)
for %%B in (face_detector.onnx geometry.npz params.onnx landmarks.onnx) do (
    if not exist "%%B" (
        echo [MISSING] %%B
        set "STATUS=1"
    ) else (
        for %%S in ("%%B") do (
            if %%~zS LSS 100000 (
                echo [STUB] %%B ^(%%~zS bytes^)
                set "STATUS=1"
            ) else (
                echo [OK] %%B ^(%%~zS bytes^)
            )
        )
    )
)
if exist "landmarks_fp16.onnx" (
    for %%S in ("landmarks_fp16.onnx") do echo [OK] landmarks_fp16.onnx ^(%%~zS bytes^)
) else (
    echo [INFO] landmarks_fp16.onnx not present ^(CPU-only mode^)
)
if exist "webcam_config.bat" call "webcam_config.bat"
if "%GNM_DEVICE%"=="" set "GNM_DEVICE=auto"
if "%STATUS%"=="0" (
    ".venv\Scripts\python.exe" -c "import os; from web.fast_estimator import FastEstimator; e = FastEstimator(refine=True, device=os.environ.get('GNM_DEVICE', 'auto')); print('[OK] FastEstimator ->', e.active_provider, '|', e.landmark_model)"
    if errorlevel 1 set "STATUS=1"
)
if "%STATUS%"=="0" (
    echo All checks passed. Run "run_webcam.bat" to start.
) else (
    echo One or more checks failed. Run "configure.bat" to provision missing files.
)
exit /b %STATUS%

:pip_install
if "%HAS_UV%"=="1" (
    uv pip install --python "%VENV_PY%" %*
) else (
    "%VENV_PY%" -m pip install %*
)
exit /b %errorlevel%

:pip_uninstall
if "%HAS_UV%"=="1" (
    uv pip uninstall --python "%VENV_PY%" %*
) else (
    "%VENV_PY%" -m pip uninstall -y %*
)
exit /b %errorlevel%
