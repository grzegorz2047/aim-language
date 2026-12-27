@echo off
setlocal
set "PYTHON=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -B -X utf8 "%~dp0okno.py" %*
if errorlevel 1 pause
