@echo off
REM Double-click to start Facelet. Press Ctrl+C or close this window to stop.
cd /d "%~dp0"
.venv\Scripts\python -m facelet.server %*
pause
