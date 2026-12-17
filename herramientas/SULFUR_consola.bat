@echo off
rem SULFUR with its console window (to read errors and messages while debugging).
chcp 65001 >nul
title SULFUR (console)
cd /d "%~dp0.."
set SULFUR_SPLASH=0
".venv\Scripts\python.exe" -m sulfur %*
if errorlevel 1 (
  echo.
  echo  SULFUR closed with an error. The log is in %APPDATA%\SULFUR\sulfur.log
  pause
)
