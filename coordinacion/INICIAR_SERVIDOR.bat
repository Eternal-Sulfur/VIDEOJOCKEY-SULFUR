@echo off
rem Runs the coordination server on this PC (Windows). Put the tokens in tokens.txt next to this file,
rem one line:  andres:<token>,fabian:<token>
cd /d "%~dp0"
if not exist tokens.txt (
  echo  Create coordinacion\tokens.txt with:  andres:TOKEN,fabian:TOKEN
  echo  Make each token with:  ..\.venv\Scripts\python.exe servidor.py --token
  pause & exit /b 1
)
set /p SULFUR_TOKENS=<tokens.txt
"..\.venv\Scripts\python.exe" -m pip install -q -r requirements.txt
"..\.venv\Scripts\python.exe" servidor.py
pause
