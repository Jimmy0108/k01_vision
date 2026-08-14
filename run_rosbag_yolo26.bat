@echo off
setlocal

set "ROOT=%~dp0"
set "PYTHON=%ROOT%.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo Virtual environment not found at %PYTHON%
  echo Run the setup step first.
  exit /b 1
)

"%PYTHON%" "%ROOT%process_rosbag_yolo26.py" %*
