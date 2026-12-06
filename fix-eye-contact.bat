@echo off
rem Fix eye contact in a recorded video.
rem Usage:  fix-eye-contact.bat "C:\path\to\video.mp4" [extra options]
rem You can also drag a video file onto this .bat in Explorer.
rem Extra options: see  .venv\Scripts\python.exe bin_video_file.py --help
setlocal
cd /d "%~dp0"
if "%~1"=="" (
  echo Usage: fix-eye-contact.bat "C:\path\to\video.mp4" [options]
  echo Or drag a video file onto this file.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" bin_video_file.py %*
echo.
pause
