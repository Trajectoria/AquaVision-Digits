@echo off
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "INPUT=%~1"
if "%INPUT%"=="" set "INPUT=source.mp4"
"%PY%" infer.py "%INPUT%" --stable --show -o "result-%RANDOM%.mp4"
pause
