@echo off
rem Opens SULFUR without a console window (pythonw): you see the loading screen with the logo.
rem The first time it also creates the "SULFUR" shortcut with the logo here and on the Desktop.
rem To see the console output (debugging), use herramientas\SULFUR_consola.bat
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo  Run INSTALL.bat first
  pause
  exit /b 1
)
if not exist "SULFUR.lnk" powershell -NoProfile -ExecutionPolicy Bypass -File "herramientas\crear_acceso.ps1" "%~dp0." >nul 2>&1
start "" ".venv\Scripts\pythonw.exe" -m sulfur %*
exit /b 0
