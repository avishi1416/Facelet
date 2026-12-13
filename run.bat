@echo off
REM Double-click to start Facelet. Press q in the camera window to stop.
cd /d "%~dp0"
.venv\Scripts\python -m facelet.server %*
pause
