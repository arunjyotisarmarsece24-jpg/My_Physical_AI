@echo off
cd /d "%~dp0\.."
start "" http://127.0.0.1:7860
python 05_nvidia_style_physical_ai_studio\app_online.py
pause
