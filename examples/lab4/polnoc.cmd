@echo off
setlocal
set "PYTHON=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -I -X utf8 "%~dp0north.py" --model "%~dp0raster.onnx"
if errorlevel 1 (
  echo Sprawdz instalacje Pythona, Tk, NumPy i ONNX Runtime. Zobacz docs\laboratorium-4.md.
  pause
  exit /b 1
)
