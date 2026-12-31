@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -B v2_console.py --ice --run runs/lyney-specialist --port 8776 --open
if errorlevel 1 pause
