@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
    echo Run windows\setup.bat while online first.
    pause
    exit /b 1
)
set "DEVICE=auto"
if /i "%~1"=="cpu" set "DEVICE=cpu"
".venv\Scripts\python.exe" -u src\gradio_demo.py --run-dir "%CD%\t4-v2" --device "%DEVICE%" --open-browser
set "STATUS=%ERRORLEVEL%"
if not "%STATUS%"=="0" pause
exit /b %STATUS%
