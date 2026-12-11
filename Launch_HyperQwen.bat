@echo off
setlocal
set "PYTHON=%USERPROFILE%\.unsloth\studio\unsloth_studio\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
cd /d "%~dp0"
"%PYTHON%" -m hyperqwen serve --profile turbo --port 8080 --open
pause
