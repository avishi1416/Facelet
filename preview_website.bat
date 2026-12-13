@echo off
REM Double-click to preview the website version (face tracking runs in the browser).
cd /d "%~dp0"
.venv\Scripts\python -m facelet.server --preview-website
pause
