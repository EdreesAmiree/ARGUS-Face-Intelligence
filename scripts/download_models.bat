@echo off
REM ARGUS model fetch — Windows. Delegates to the Python fetcher.
cd /d "%~dp0\.."
python scripts\download_models.py
pause
