@echo off
setlocal

set "ROOT=%~dp0"
set "PYTHON=%ROOT%.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo Virtual environment not found at %PYTHON%
  echo Run the setup step first.
  pause
  exit /b 1
)

"%PYTHON%" "%ROOT%visual_prompt_annotator_gui.py"
