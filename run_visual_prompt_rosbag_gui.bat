@echo off
setlocal

set "ROOT=%~dp0"
set "PYTHON=%ROOT%.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo Virtual environment not found at %PYTHON%
  pause
  exit /b 1
)

"%PYTHON%" "%ROOT%visual_prompt_rosbag_gui.py"
