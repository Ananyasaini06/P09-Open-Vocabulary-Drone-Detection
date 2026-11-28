@echo off
setlocal
cd /d "%~dp0.."
where py >nul 2>&1 || goto python_error
py -3.12-64 -c "import sys" >nul 2>&1 || goto python_error
if not exist ".venv\Scripts\python.exe" (
    py -3.12-64 -m venv .venv || goto failed
)
set "PY=%CD%\.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip || goto failed
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
nvidia-smi -L >nul 2>&1
if not errorlevel 1 set "TORCH_INDEX=https://download.pytorch.org/whl/cu124"
"%PY%" -m pip install --index-url "%TORCH_INDEX%" torch==2.6.0 torchvision==0.21.0 || goto failed
"%PY%" -m pip install -r requirements.txt -r requirements-demo.txt || goto failed
"%PY%" -m pip check || goto failed
"%PY%" -c "import gradio, torch, torchvision; print('CUDA available:', torch.cuda.is_available())" || goto failed
echo Setup complete. Download t4-v2 into the project folder, then double-click launch.bat.
pause
exit /b 0

:python_error
echo Install 64-bit Python 3.12 from python.org with the Windows py launcher, then rerun setup.bat.
pause
exit /b 1

:failed
echo Setup failed. Review the error above before running setup.bat again.
pause
exit /b 1
