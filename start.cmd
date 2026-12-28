@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" run.py --console
start "" "http://127.0.0.1:8765/"
