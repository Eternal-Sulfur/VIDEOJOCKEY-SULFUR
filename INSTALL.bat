@echo off
chcp 65001 >nul
title SULFUR - setup
cd /d "%~dp0"
echo.
echo  ===== SULFUR: setup (first time only) =====
echo.
set PY=
py -3.12 --version >nul 2>&1 && set PY=py -3.12
if not defined PY ( py -3 --version >nul 2>&1 && set PY=py -3 )
if not defined PY ( python --version >nul 2>&1 && set PY=python )
if not defined PY (
  echo  Python was not found. Install Python 3.12 from https://www.python.org/downloads/
  echo  and tick "Add python.exe to PATH". Then run this file again.
  pause
  exit /b 1
)
echo  Using: %PY%
%PY% --version
if not exist ".venv\Scripts\python.exe" (
  echo  Creating .venv environment ...
  %PY% -m venv .venv || goto error
)
echo  Installing libraries (this can take a few minutes) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto error
echo.
echo  Creating the SULFUR shortcut (with the logo) here and on the Desktop ...
powershell -NoProfile -ExecutionPolicy Bypass -File "herramientas\crear_acceso.ps1" "%~dp0."
echo.
echo  Done. Open the SULFUR shortcut (or SULFUR.bat) to start.
echo.
pause
exit /b 0
:error
echo.
echo  Setup failed. Copy the text above and send it over.
pause
exit /b 1
