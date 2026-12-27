@echo off
setlocal
pushd "%~dp0..\.."
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -X utf8 aim.py text studio
) else (
  python -X utf8 aim.py text studio
)
if errorlevel 1 pause
popd
endlocal
