@echo off
setlocal
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
if exist "%~dp0.venv-directml\Scripts\python.exe" (
  if /i "%~1"=="devices" set "PYTHON=%~dp0.venv-directml\Scripts\python.exe"
  if /i "%~1"=="run" set "PYTHON=%~dp0.venv-directml\Scripts\python.exe"
)
"%PYTHON%" -X utf8 "%~dp0aim.py" %*
