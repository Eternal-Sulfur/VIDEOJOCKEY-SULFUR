@echo off
chcp 65001 >nul
title SULFUR
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo  Run INSTALL.bat first
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m sulfur %*
if errorlevel 1 (
  echo.
  echo  SULFUR closed with an error. The log is in %APPDATA%\SULFUR\sulfur.log
  pause
)
