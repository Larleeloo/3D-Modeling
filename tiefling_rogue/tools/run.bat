@echo off
REM Convenience wrapper: tools\run.bat build^|render^|all^|open^|check [options]
cd /d "%~dp0.."
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 tools\blender_runner.py %*
) else (
    python tools\blender_runner.py %*
)
exit /b %errorlevel%
