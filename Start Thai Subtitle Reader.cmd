@echo off
setlocal
cd /d "%~dp0"
set "HF_HUB_OFFLINE=1"

if not exist "work\envs\jai-tts\Scripts\python.exe" (
    echo JaiTTS environment was not found.
    echo Please keep the work folder in this project directory.
    pause
    exit /b 1
)

"work\envs\jai-tts\Scripts\python.exe" "run_app.py"
if errorlevel 1 pause
