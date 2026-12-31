@echo off
rem Double-click this file to install (first time only) and start the eye check app.
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Get it from https://www.python.org/downloads/
  echo Tick "Add Python to PATH" while installing, then double-click this file again.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe %PY% -m venv .venv
if not exist .venv\installed.txt (
  echo Installing. This needs internet and can take several minutes...
  .venv\Scripts\python.exe -m pip install -r requirements-app.txt
  if errorlevel 1 (
    echo.
    echo Installation failed. Send a photo of this window to the developer.
    pause
    exit /b 1
  )
  echo ok> .venv\installed.txt
)
.venv\Scripts\python.exe patient_app.py
echo.
echo The app has stopped. If you see an error above, send a photo of this window to the developer.
pause
