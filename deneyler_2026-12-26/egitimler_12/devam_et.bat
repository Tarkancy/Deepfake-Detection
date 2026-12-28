@echo off
cd /d "%~dp0..\.."
set PYTHONUTF8=1
.venv\Scripts\python.exe -u "%~dp0hepsini_calistir.py"
pause
