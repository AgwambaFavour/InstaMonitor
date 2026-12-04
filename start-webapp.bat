@echo off
title InstaMonitor web app
cd /d "%~dp0"
python webapp.py
echo.
echo Web app stopped. Press any key to close.
pause >nul
